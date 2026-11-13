# GPU/accelerator near-field evaluation.
#
# One accelerator thread owns one observation point and streams both the
# outgoing Riccati-Hankel and angular recurrences.  This removes the four
# O(N) temporary arrays allocated by the scalar CPU implementation.  The
# radial recurrence is applied directly to ξₙ = ψₙ - iχₙ; unlike a forward
# recurrence for ψₙ alone, this outgoing solution remains stable through and
# beyond the n ≈ kr turning point.

"""
    MieGPUPlan

Accelerator-resident Mie coefficients for repeated near-field evaluations.
Construct with [`mie_gpu_plan`](@ref).  The current implementation uses
`Float32` arithmetic and stores real and imaginary coefficient parts
separately for coalesced accelerator access.
"""
struct MieGPUPlan{B, V}
    backend::B
    a_re::V
    a_im::V
    b_re::V
    b_im::V
    workgroupsize::Int
end

struct MieGPUExpansionPlan{L, B, CV, RV}
    backend::B
    a::CV
    b::CV
    inv_n::RV
    en_scale::RV
    workgroupsize::Int
end

struct MieGPUAdaptivePlan{D, Q, T}
    df32::D
    mf32x4::Q
    x::T
    shadow_margin::Float64
end

function _backend_copy(backend, host::AbstractArray{T}) where {T}
    device = KernelAbstractions.allocate(backend, T, size(host))
    copyto!(device, host)
    return device
end

function _expansion_plan(backend, a, b, ::Type{T}, limbs, workgroupsize) where {T}
    N = length(a)
    CT = MieComplex{T}
    a_exp = Vector{CT}(undef, N)
    b_exp = Vector{CT}(undef, N)
    inv_n = Vector{T}(undef, N)
    en_scale = Vector{T}(undef, N)
    @inbounds for n in 1:N
        a_exp[n] = CT(
            split_expansion(T, real(a[n])),
            split_expansion(T, imag(a[n])),
        )
        b_exp[n] = CT(
            split_expansion(T, real(b[n])),
            split_expansion(T, imag(b[n])),
        )
        inv_n[n] = split_expansion(T, inv(BigFloat(n)))
        en_scale[n] = split_expansion(
            T, BigFloat(2n + 1) / (BigFloat(n) * BigFloat(n + 1)),
        )
    end
    a_dev = _backend_copy(backend, a_exp)
    b_dev = _backend_copy(backend, b_exp)
    inv_n_dev = _backend_copy(backend, inv_n)
    en_scale_dev = _backend_copy(backend, en_scale)
    return MieGPUExpansionPlan{limbs,typeof(backend),
                               typeof(a_dev),typeof(inv_n_dev)}(
        backend,
        a_dev,
        b_dev,
        inv_n_dev,
        en_scale_dev,
        Int(workgroupsize),
    )
end

"""
    mie_gpu_plan(backend, a, b; precision=:mf32x4, x=nothing,
                 shadow_margin=1.05, workgroupsize=128)

Copy precomputed Mie coefficients to a KernelAbstractions backend.  Coefficients
may be computed in a wider CPU type.  `precision=:mf32x4` (the default) uses
MultiFloats.jl's normalized four-word Float32 expansion; `:df32` and
`:mf32x2` use its two-word expansion. `:qf32` remains an alias for the
four-word production path. `:f32` selects the fastest plain-Float32
diagnostic path.
`precision=:adaptive` builds both `:df32` and `:mf32x4` plans and uses the
four-word path only in the geometric shadow; this mode requires the boundary
size parameter `x`.
"""
function mie_gpu_plan(backend::KernelAbstractions.Backend,
                      a::AbstractVector{<:Complex},
                      b::AbstractVector{<:Complex};
                      precision::Symbol = :mf32x4,
                      x::Union{Nothing,Real} = nothing,
                      shadow_margin::Real = 1.05,
                      workgroupsize::Integer = 128)
    length(a) == length(b) || throw(ArgumentError("a and b must have equal length"))
    isempty(a) && throw(ArgumentError("at least one coefficient is required"))
    workgroupsize ≥ 1 || throw(ArgumentError("workgroupsize must be positive"))
    if precision === :adaptive
        isnothing(x) &&
            throw(ArgumentError("precision=:adaptive requires boundary size parameter x"))
        shadow_margin ≥ 1 ||
            throw(ArgumentError("shadow_margin must be at least 1"))
        df = mie_gpu_plan(backend, a, b; precision = :df32,
                          workgroupsize = workgroupsize)
        mf = mie_gpu_plan(backend, a, b; precision = :mf32x4,
                          workgroupsize = workgroupsize)
        return MieGPUAdaptivePlan(df, mf, x, Float64(shadow_margin))
    elseif precision === :f32
        a_re = Float32.(real.(a))
        a_im = Float32.(imag.(a))
        b_re = Float32.(real.(b))
        b_im = Float32.(imag.(b))
        return MieGPUPlan(
            backend,
            _backend_copy(backend, a_re),
            _backend_copy(backend, a_im),
            _backend_copy(backend, b_re),
            _backend_copy(backend, b_im),
            Int(workgroupsize),
        )
    elseif precision === :df32 || precision === :mf32x2
        return _expansion_plan(
            backend, a, b, MieFloat32x2, 2, workgroupsize,
        )
    elseif precision === :qf32 || precision === :mf32x4
        return _expansion_plan(
            backend, a, b, MieFloat32x4, 4, workgroupsize,
        )
    else
        throw(ArgumentError(
            "precision must be :adaptive, :mf32x4, :qf32, :mf32x2, :df32, or :f32",
        ))
    end
end

@inline function _cmul(ar, ai, br, bi)
    return muladd(-ai, bi, ar * br), muladd(ar, bi, ai * br)
end

@kernel function _mie_near_field_expansion_kernel!(
    Er_re, Er_im, Eθ_re, Eθ_im, Eφ_re, Eφ_im,
    @Const(a), @Const(b), @Const(inv_n), @Const(en_scale),
    @Const(inv_kr), @Const(μ), @Const(sinθ),
    @Const(cosφ), @Const(sinφ),
    @Const(sin_kr), @Const(cos_kr),
    @Const(sin_phase), @Const(cos_phase),
    N,
)
    I = @index(Global, Linear)
    ikr = inv_kr[I]
    z = zero(ikr)
    o = one(ikr)
    mui = μ[I]
    sti = sinθ[I]
    cpi = cosφ[I]
    spi = sinφ[I]

    inc = MieComplex(cos_phase[I], sin_phase[I])
    er = cscale(inc, sti * cpi)
    et = cscale(inc, mui * cpi)
    ep = cscale(inc, -spi)

    sk = sin_kr[I]
    ck = cos_kr[I]
    ξm = MieComplex(sk, -ck)
    ξn = MieComplex(sk * ikr - ck, -(ck * ikr + sk))

    πm = z
    πn = o
    phase = Int32(1)

    @inbounds for n in 1:N
        nf = word(ikr, Float32(n))
        np1f = word(ikr, Float32(n + 1))
        invnf = inv_n[n]
        τn = nf * mui * πn - np1f * πm

        dξ = csub(ξm, cscale(ξn, nf * ikr))
        z3 = cscale(ξn, ikr)
        dz3 = cscale(dξ, ikr)
        an = a[n]
        bn = b[n]

        # Eₙ n(n+1) simplifies to iⁿ(2n+1), avoiding a large product
        # followed by a small division.  Apply iⁿ by an exact sign/swap
        # instead of a general complex expansion multiplication.
        radial_term = cipow(
            cscale(
                cimul(an, z3),
                word(ikr, Float32(2n + 1)) * cpi * sti * πn * ikr,
            ),
            phase,
        )
        er = cadd(er, radial_term)

        θinside = csub(
            cscale(cimul(an, dz3), cpi * τn),
            cscale(cmul(bn, z3), cpi * πn),
        )
        et = cadd(et, cipow(cscale(θinside, en_scale[n]), phase))

        φinside = cadd(
            cscale(cimul(an, dz3), -(spi * πn)),
            cscale(cmul(bn, z3), spi * τn),
        )
        ep = cadd(ep, cipow(cscale(φinside, en_scale[n]), phase))

        if n < N
            rec = (word(ikr, 2.0f0) + invnf) * nf * ikr
            ξp = csub(cscale(ξn, rec), ξm)
            ξm = ξn
            ξn = ξp

            πp = (word(ikr, 2.0f0) + invnf) * mui * πn -
                 (o + invnf) * πm
            πm = πn
            πn = πp

            phase = (phase + Int32(1)) & Int32(3)
        end
    end

    Er_re[I] = leading(er.re)
    Er_im[I] = leading(er.im)
    Eθ_re[I] = leading(et.re)
    Eθ_im[I] = leading(et.im)
    Eφ_re[I] = leading(ep.re)
    Eφ_im[I] = leading(ep.im)
end

@inline function _cscale(ar, ai, s)
    return ar * s, ai * s
end

function _observation_seeds_expansion(::Type{T}, kr, μ, φ) where {T}
    length(kr) == length(μ) == length(φ) ||
        throw(ArgumentError("kr, μ, and φ must have equal lengths"))
    P = length(kr)
    inv_kr = Vector{T}(undef, P)
    μf = Vector{T}(undef, P)
    sinθ = Vector{T}(undef, P)
    cosφ = Vector{T}(undef, P)
    sinφ = Vector{T}(undef, P)
    sin_kr = Vector{T}(undef, P)
    cos_kr = Vector{T}(undef, P)
    sin_phase = Vector{T}(undef, P)
    cos_phase = Vector{T}(undef, P)

    @inbounds for i in eachindex(kr, μ, φ)
        kri = kr[i]
        mui = μ[i]
        φi = φ[i]
        inv_kr[i] = split_expansion(T, inv(kri))
        μf[i] = split_expansion(T, mui)
        sinθ[i] = split_expansion(
            T, sqrt(max(zero(mui), one(mui) - mui * mui)),
        )
        sinφi, cosφi = RiccatiBessel.wide_sincos(φi)
        sinkri, coskri = RiccatiBessel.wide_sincos(kri)
        sinpi, cospi = RiccatiBessel.wide_sincos(kri * mui)
        cosφ[i] = split_expansion(T, cosφi)
        sinφ[i] = split_expansion(T, sinφi)
        sin_kr[i] = split_expansion(T, sinkri)
        cos_kr[i] = split_expansion(T, coskri)
        sin_phase[i] = split_expansion(T, sinpi)
        cos_phase[i] = split_expansion(T, cospi)
    end
    return (; inv_kr, μ = μf, sinθ, cosφ, sinφ, sin_kr, cos_kr,
            sin_phase, cos_phase)
end

@kernel function _mie_near_field_f32_kernel!(
    Er_re, Er_im, Eθ_re, Eθ_im, Eφ_re, Eφ_im,
    @Const(a_re), @Const(a_im), @Const(b_re), @Const(b_im),
    @Const(inv_kr), @Const(μ), @Const(sinθ),
    @Const(cosφ), @Const(sinφ),
    @Const(sin_kr), @Const(cos_kr),
    @Const(sin_phase), @Const(cos_phase),
    N,
)
    I = @index(Global, Linear)

    ikr = inv_kr[I]
    mui = μ[I]
    sti = sinθ[I]
    cpi = cosφ[I]
    spi = sinφ[I]

    # Analytic incident plane wave, with its large-argument phase reduced on
    # the CPU before launch.
    inc_re = cos_phase[I]
    inc_im = sin_phase[I]
    er_r = sti * cpi * inc_re
    er_i = sti * cpi * inc_im
    et_r = mui * cpi * inc_re
    et_i = mui * cpi * inc_im
    ep_r = -spi * inc_re
    ep_i = -spi * inc_im

    # ξ₀ = sin(kr) - i cos(kr)
    sk = sin_kr[I]
    ck = cos_kr[I]
    ξm_r = sk
    ξm_i = -ck

    # ξ₁ = sin(kr)/kr - cos(kr) - i(cos(kr)/kr + sin(kr))
    ξn_r = muladd(sk, ikr, -ck)
    ξn_i = -muladd(ck, ikr, sk)

    πm = 0.0f0
    πn = 1.0f0
    ip_r = 0.0f0
    ip_i = 1.0f0

    @inbounds for n in 1:N
        nf = Float32(n)
        np1f = Float32(n + 1)
        τn = muladd(nf * mui, πn, -np1f * πm)
        en_scale = Float32(2n + 1) / (nf * np1f)
        en_r = ip_r * en_scale
        en_i = ip_i * en_scale

        # ξₙ' = ξₙ₋₁ - n ξₙ/kr
        dξ_r = muladd(-nf * ikr, ξn_r, ξm_r)
        dξ_i = muladd(-nf * ikr, ξn_i, ξm_i)
        z_r = ξn_r * ikr
        z_i = ξn_i * ikr
        dz_r = dξ_r * ikr
        dz_i = dξ_i * ikr

        an_r = a_re[n]
        an_i = a_im[n]
        bn_r = b_re[n]
        bn_i = b_im[n]

        # Eᵣ += Eₙ i aₙ n(n+1) cosφ sinθ πₙ ξₙ/(kr)²
        az_r, az_i = _cmul(an_r, an_i, z_r, z_i)
        iaz_r, iaz_i = -az_i, az_r
        radial_scale = nf * np1f * cpi * sti * πn * ikr
        tr_r, tr_i = _cscale(iaz_r, iaz_i, radial_scale)
        tr_r, tr_i = _cmul(en_r, en_i, tr_r, tr_i)
        er_r += tr_r
        er_i += tr_i

        # Eθ += Eₙ(i aₙ cosφ τₙ ξₙ'/kr - bₙ cosφ πₙ ξₙ/kr)
        ad_r, ad_i = _cmul(an_r, an_i, dz_r, dz_i)
        iad_r, iad_i = -ad_i, ad_r
        tz1_r, tz1_i = _cscale(iad_r, iad_i, cpi * τn)
        bz_r, bz_i = _cmul(bn_r, bn_i, z_r, z_i)
        tz2_r, tz2_i = _cscale(bz_r, bz_i, cpi * πn)
        tt_r = tz1_r - tz2_r
        tt_i = tz1_i - tz2_i
        tt_r, tt_i = _cmul(en_r, en_i, tt_r, tt_i)
        et_r += tt_r
        et_i += tt_i

        # Eφ += Eₙ(-i aₙ sinφ πₙ ξₙ'/kr + bₙ sinφ τₙ ξₙ/kr)
        tp1_r, tp1_i = _cscale(iad_r, iad_i, -spi * πn)
        tp2_r, tp2_i = _cscale(bz_r, bz_i, spi * τn)
        tp_r = tp1_r + tp2_r
        tp_i = tp1_i + tp2_i
        tp_r, tp_i = _cmul(en_r, en_i, tp_r, tp_i)
        ep_r += tp_r
        ep_i += tp_i

        if n < N
            rec = Float32(2n + 1) * ikr
            ξp_r = muladd(rec, ξn_r, -ξm_r)
            ξp_i = muladd(rec, ξn_i, -ξm_i)
            ξm_r = ξn_r
            ξm_i = ξn_i
            ξn_r = ξp_r
            ξn_i = ξp_i

            πp = muladd((Float32(2n + 1) / nf) * mui, πn,
                        -(np1f / nf) * πm)
            πm = πn
            πn = πp

            # Exact cycle iⁿ without trigonometry.
            old_ip_r = ip_r
            ip_r = -ip_i
            ip_i = old_ip_r
        end
    end

    Er_re[I] = er_r
    Er_im[I] = er_i
    Eθ_re[I] = et_r
    Eθ_im[I] = et_i
    Eφ_re[I] = ep_r
    Eφ_im[I] = ep_i
end

function _observation_seeds(kr, μ, φ)
    length(kr) == length(μ) == length(φ) ||
        throw(ArgumentError("kr, μ, and φ must have equal lengths"))
    P = length(kr)
    inv_kr = Vector{Float32}(undef, P)
    μf = Vector{Float32}(undef, P)
    sinθ = Vector{Float32}(undef, P)
    cosφ = Vector{Float32}(undef, P)
    sinφ = Vector{Float32}(undef, P)
    sin_kr = Vector{Float32}(undef, P)
    cos_kr = Vector{Float32}(undef, P)
    sin_phase = Vector{Float32}(undef, P)
    cos_phase = Vector{Float32}(undef, P)

    @inbounds for i in eachindex(kr, μ, φ)
        kri = kr[i]
        mui = μ[i]
        φi = φ[i]
        inv_kr[i] = Float32(inv(kri))
        μf[i] = Float32(mui)
        sinθ[i] = Float32(sqrt(max(zero(mui), one(mui) - mui * mui)))
        sinφi, cosφi = RiccatiBessel.wide_sincos(φi)
        sinkri, coskri = RiccatiBessel.wide_sincos(kri)
        sinpi, cospi = RiccatiBessel.wide_sincos(kri * mui)
        cosφ[i] = Float32(cosφi)
        sinφ[i] = Float32(sinφi)
        sin_kr[i] = Float32(sinkri)
        cos_kr[i] = Float32(coskri)
        sin_phase[i] = Float32(sinpi)
        cos_phase[i] = Float32(cospi)
    end
    return (; inv_kr, μ = μf, sinθ, cosφ, sinφ, sin_kr, cos_kr,
            sin_phase, cos_phase)
end

"""
    mie_near_field_gpu(plan, kr, μ, φ; synchronize=true)

Evaluate the total external field at a vector of observation points on the
plan's accelerator.  Large-argument trigonometric phases are reduced in the
input type on the CPU before conversion to `Float32`; the O(points × orders)
Mie series is evaluated by a KernelAbstractions kernel.

Returns accelerator arrays `(Er, Eθ, Eφ)`, each `ComplexF32`.
"""
function mie_near_field_gpu(plan::MieGPUPlan,
                            kr::AbstractVector{<:Real},
                            μ::AbstractVector{<:Real},
                            φ::AbstractVector{<:Real};
                            synchronize::Bool = true)
    seeds = _observation_seeds(kr, μ, φ)
    backend = plan.backend
    device_seeds = map(x -> _backend_copy(backend, x), seeds)
    P = length(kr)

    output_parts = ntuple(_ -> KernelAbstractions.allocate(backend, Float32, P), 6)
    kernel! = _mie_near_field_f32_kernel!(backend, plan.workgroupsize)
    kernel!(
        output_parts...,
        plan.a_re, plan.a_im, plan.b_re, plan.b_im,
        device_seeds...,
        length(plan.a_re);
        ndrange = P,
    )
    synchronize && KernelAbstractions.synchronize(backend)

    Er = complex.(output_parts[1], output_parts[2])
    Eθ = complex.(output_parts[3], output_parts[4])
    Eφ = complex.(output_parts[5], output_parts[6])
    return (Er = Er, Eθ = Eθ, Eφ = Eφ)
end

function mie_near_field_gpu(plan::MieGPUExpansionPlan,
                            kr::AbstractVector{<:Real},
                            μ::AbstractVector{<:Real},
                            φ::AbstractVector{<:Real};
                            synchronize::Bool = true)
    T = eltype(plan.inv_n)
    seeds = _observation_seeds_expansion(T, kr, μ, φ)
    backend = plan.backend
    device_seeds = map(x -> _backend_copy(backend, x), seeds)
    P = length(kr)

    output_parts = ntuple(_ -> KernelAbstractions.allocate(backend, Float32, P), 6)
    kernel! = _mie_near_field_expansion_kernel!(backend, plan.workgroupsize)
    kernel!(
        output_parts...,
        plan.a, plan.b, plan.inv_n, plan.en_scale,
        device_seeds...,
        length(plan.a);
        ndrange = P,
    )
    synchronize && KernelAbstractions.synchronize(backend)

    Er = complex.(output_parts[1], output_parts[2])
    Eθ = complex.(output_parts[3], output_parts[4])
    Eφ = complex.(output_parts[5], output_parts[6])
    return (Er = Er, Eθ = Eθ, Eφ = Eφ)
end

"""
Adaptive accelerator evaluation.  Observation points inside the downstream
geometric shadow use four Float32 limbs; all other points use the much faster
two-limb kernel.  The small gather/scatter is performed on the host, which is
negligible compared with the O(points × orders) series and avoids warp
divergence between two very different arithmetic paths.
"""
function mie_near_field_gpu(plan::MieGPUAdaptivePlan,
                            kr::AbstractVector{<:Real},
                            μ::AbstractVector{<:Real},
                            φ::AbstractVector{<:Real};
                            synchronize::Bool = true)
    length(kr) == length(μ) == length(φ) ||
        throw(ArgumentError("kr, μ, and φ must have equal lengths"))
    P = length(kr)
    shadow = Int[]
    regular = Int[]
    sizehint!(shadow, P ÷ 4)
    sizehint!(regular, P)
    @inbounds for i in eachindex(kr, μ)
        mui = μ[i]
        sinθi = sqrt(max(zero(mui), one(mui) - mui * mui))
        in_shadow = mui > zero(mui) &&
                    kr[i] * sinθi ≤ plan.shadow_margin * plan.x
        push!(in_shadow ? shadow : regular, i)
    end

    Er = Vector{ComplexF32}(undef, P)
    Eθ = Vector{ComplexF32}(undef, P)
    Eφ = Vector{ComplexF32}(undef, P)

    if !isempty(regular)
        out = mie_near_field_gpu(
            plan.df32, kr[regular], μ[regular], φ[regular];
            synchronize = synchronize,
        )
        Er[regular] = Array(out.Er)
        Eθ[regular] = Array(out.Eθ)
        Eφ[regular] = Array(out.Eφ)
    end
    if !isempty(shadow)
        out = mie_near_field_gpu(
            plan.mf32x4, kr[shadow], μ[shadow], φ[shadow];
            synchronize = synchronize,
        )
        Er[shadow] = Array(out.Er)
        Eθ[shadow] = Array(out.Eθ)
        Eφ[shadow] = Array(out.Eφ)
    end

    backend = plan.df32.backend
    return (
        Er = _backend_copy(backend, Er),
        Eθ = _backend_copy(backend, Eθ),
        Eφ = _backend_copy(backend, Eφ),
    )
end
