using KernelAbstractions

@testset "KernelAbstractions near field" begin
    x = 30.0
    m = 1.5 + 0.03im
    coeffs = mie_coefficients(x, m)
    kr = [30.03, 36.0, 45.0, 75.0]
    μ = [-0.8, -0.1, 0.45, 0.9]
    φ = [0.0, 0.2, 0.7, 1.1]
    refs = [mie_near_field(coeffs.a, coeffs.b, kr[i], μ[i], φ[i])
            for i in eachindex(kr)]

    for (precision, tol) in ((:f32, 2e-5), (:df32, 2e-7))
        plan = mie_gpu_plan(KernelAbstractions.CPU(), coeffs.a, coeffs.b;
                            precision)
        out = mie_near_field_gpu(plan, kr, μ, φ)
        for i in eachindex(kr)
            got = (out.Er[i], out.Eθ[i], out.Eφ[i])
            relative_field_error =
                sqrt(sum(abs2, got .- refs[i]) / sum(abs2, refs[i]))
            @test relative_field_error < tol
        end
    end

    # Verify the Mie-specific complex primitives layered over MultiFloats,
    # including the exact i^n sign/swap path used in the device kernel.
    setprecision(BigFloat, 160) do
        MMF = Mie.MieMultiFloats
        T = MMF.MieFloat32x4
        a = MMF.MieComplex(
            MMF.split_expansion(T, big"1.0000000000000000000000000001"),
            MMF.split_expansion(T, big"-0.1250000000000000000000000003"),
        )
        b = MMF.MieComplex(
            MMF.split_expansion(T, big"0.9999999999999999999999999999"),
            MMF.split_expansion(T, big"0.0625000000000000000000000002"),
        )
        got = MMF.cimul(a, b)
        aref = complex(
            big"1.0000000000000000000000000001",
            -big"0.1250000000000000000000000003",
        )
        bref = complex(
            big"0.9999999999999999999999999999",
            big"0.0625000000000000000000000002",
        )
        ref = im * aref * bref
        @test abs(BigFloat(got.re) - real(ref)) < big"1e-28"
        @test abs(BigFloat(got.im) - imag(ref)) < big"1e-28"

        rotated = MMF.cipow(got, Int32(3))
        @test BigFloat(rotated.re) == BigFloat(got.im)
        @test BigFloat(rotated.im) == -BigFloat(got.re)
    end
end

if get(ENV, "MIE_GPU_TEST", "") == "1"
    using CUDA

    @testset "CUDA near field" begin
        @test CUDA.functional()
        x = 100.0
        coeffs = mie_coefficients(x, 1.5 + 0.02im)
        kr = [100.1, 120.0, 200.0]
        μ = [-0.7, 0.2, 0.95]
        φ = [0.0, 0.3, 0.0]
        plan = mie_gpu_plan(CUDABackend(), coeffs.a, coeffs.b;
                            precision = :df32)
        out = mie_near_field_gpu(plan, kr, μ, φ)
        got = (Array(out.Er), Array(out.Eθ), Array(out.Eφ))
        for i in eachindex(kr)
            ref = mie_near_field(coeffs.a, coeffs.b, kr[i], μ[i], φ[i])
            field = (got[1][i], got[2][i], got[3][i])
            relative_field_error =
                sqrt(sum(abs2, field .- ref) / sum(abs2, ref))
            @test relative_field_error < 2e-6
        end
    end
end
