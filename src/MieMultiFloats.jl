module MieMultiFloats

using MultiFloats: Float32x2, Float32x4

export MieFloat32x2, MieFloat32x4, MieComplex
export split_expansion, word, leading
export cadd, csub, cmul, cscale, cimul, cipow

const MieFloat32x2 = Float32x2
const MieFloat32x4 = Float32x4

"""
    MieComplex{T}

An accelerator-friendly complex value whose real and imaginary components
are MultiFloats expansions.  It is deliberately smaller than a general
`Complex` interface: the Mie kernel only needs a handful of operations, and
specializing those operations exposes sign/swap simplifications to the GPU
compiler.
"""
struct MieComplex{T}
    re::T
    im::T
end

"""
    split_expansion(T, x)

Split a high-precision host scalar into a normalized MultiFloats expansion.
All transcendental work and argument reduction happens before this boundary;
the accelerator receives only normalized limbs.
"""
split_expansion(::Type{Float32x2}, x::Real) = Float32x2(BigFloat(x))
split_expansion(::Type{Float32x4}, x::Real) = Float32x4(BigFloat(x))

@inline word(::Float32x2, x::Float32) = Float32x2(x)
@inline word(::Float32x4, x::Float32) = Float32x4(x)
@inline leading(x::Float32x2) = x._limbs[1]
@inline leading(x::Float32x4) = x._limbs[1]

@inline cadd(a::MieComplex{T}, b::MieComplex{T}) where {T} =
    MieComplex{T}(a.re + b.re, a.im + b.im)

@inline csub(a::MieComplex{T}, b::MieComplex{T}) where {T} =
    MieComplex{T}(a.re - b.re, a.im - b.im)

@inline cmul(a::MieComplex{T}, b::MieComplex{T}) where {T} =
    MieComplex{T}(
        a.re * b.re - a.im * b.im,
        a.re * b.im + a.im * b.re,
    )

@inline cscale(a::MieComplex{T}, s::T) where {T} =
    MieComplex{T}(a.re * s, a.im * s)

"""
    cimul(a, b)

Compute `im * a * b` directly.  Compared with `im * cmul(a, b)`, this avoids
constructing and subsequently rotating an intermediate complex expansion.
"""
@inline cimul(a::MieComplex{T}, b::MieComplex{T}) where {T} =
    MieComplex{T}(
        -(a.re * b.im + a.im * b.re),
        a.re * b.re - a.im * b.im,
    )

"""
    cipow(a, quadrant)

Multiply by `im^quadrant` using only sign changes and component swaps.  The
Mie prefactor cycles through these four values exactly, so general complex
multiplication would waste expansion products and introduce needless
rounding.
"""
@inline function cipow(a::MieComplex{T}, quadrant::Int32) where {T}
    q = quadrant & Int32(3)
    q == Int32(0) && return a
    q == Int32(1) && return MieComplex{T}(-a.im, a.re)
    q == Int32(2) && return MieComplex{T}(-a.re, -a.im)
    return MieComplex{T}(a.im, -a.re)
end

end # module
