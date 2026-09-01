
@testset "interface LocationScaleLowRank" begin
    @testset "$(basedist) rank=$(rank) $(realtype)" for basedist in
                                                        [:gaussian, :gaussian_nonstd],
        n_rank in [1, 2],
        realtype in [Float32, Float64]

        n_dims = 10
        n_montecarlo = 1000_000

        location = randn(realtype, n_dims)
        scale_diag = ones(realtype, n_dims)
        scale_factors = randn(realtype, n_dims, n_rank)

        q = if basedist == :gaussian
            LowRankGaussian(location, scale_diag, scale_factors)
        elseif basedist == :gaussian_nonstd
            MvLocationScaleLowRank(
                location, scale_diag, scale_factors, Normal(realtype(3), realtype(3))
            )
        end

        q_true = if basedist == :gaussian
            μ = location
            Σ = Diagonal(scale_diag .^ 2) + scale_factors * scale_factors'
            MvNormal(location, Σ)
        elseif basedist == :gaussian_nonstd
            μ = location + scale_diag .* fill(3, n_dims) + scale_factors * fill(3, n_rank)
            Σ = 3^2 * (Diagonal(scale_diag .^ 2) + scale_factors * scale_factors')
            MvNormal(μ, Σ)
        end

        @testset "eltype" begin
            @test eltype(q) == realtype
        end

        @testset "logpdf" begin
            z = rand(q)
            @test logpdf(q, z) ≈ logpdf(q_true, z) rtol = realtype(1e-2)
            @test eltype(logpdf(q, z)) == realtype

            @test logpdf(q, z; non_differentiable=true) ≈ logpdf(q_true, z) rtol = realtype(
                1e-2
            )
            @test eltype(logpdf(q, z; non_differentiable=true)) == realtype
        end

        @testset "entropy" begin
            @test eltype(entropy(q)) == realtype
            @test entropy(q) ≈ entropy(q_true)
        end

        @testset "length" begin
            @test length(q) == n_dims
        end

        @testset "statistics" begin
            @testset "mean" begin
                @test eltype(mean(q)) == realtype
                @test mean(q) ≈ mean(q_true)
            end
            @testset "var" begin
                @test eltype(var(q)) == realtype
                @test var(q) ≈ var(q_true)
            end
            @testset "cov" begin
                @test eltype(cov(q)) == realtype
                @test cov(q) ≈ cov(q_true)
            end
        end

        @testset "sampling" begin
            @testset "rand" begin
                z_samples = mapreduce(x -> rand(q), hcat, 1:n_montecarlo)
                @test eltype(z_samples) == realtype
                @test dropdims(mean(z_samples; dims=2); dims=2) ≈ mean(q_true) rtol = realtype(
                    1e-2
                )
                @test dropdims(var(z_samples; dims=2); dims=2) ≈ var(q_true) rtol = realtype(
                    1e-2
                )
                @test cov(z_samples; dims=2) ≈ cov(q_true) rtol = realtype(1e-2)

                z_sample_ref = rand(StableRNG(1), q)
                @test z_sample_ref ≈ rand(StableRNG(1), q)
            end

            @testset "rand batch" begin
                z_samples = rand(q, n_montecarlo)
                @test eltype(z_samples) == realtype
                @test dropdims(mean(z_samples; dims=2); dims=2) ≈ mean(q_true) rtol = realtype(
                    1e-2
                )
                @test dropdims(var(z_samples; dims=2); dims=2) ≈ var(q_true) rtol = realtype(
                    1e-2
                )
                @test cov(z_samples; dims=2) ≈ cov(q_true) rtol = realtype(1e-2)

                samples_ref = rand(StableRNG(1), q, n_montecarlo)
                @test samples_ref ≈ rand(StableRNG(1), q, n_montecarlo)
            end

            @testset "rand! AbstractVector" begin
                res = map(1:n_montecarlo) do _
                    z_sample = Array{realtype}(undef, n_dims)
                    z_sample_ret = rand!(q, z_sample)
                    (z_sample, z_sample_ret)
                end
                z_samples = mapreduce(first, hcat, res)
                z_samples_ret = mapreduce(last, hcat, res)
                @test z_samples ≈ z_samples_ret
                @test dropdims(mean(z_samples; dims=2); dims=2) ≈ mean(q_true) rtol = realtype(
                    1e-2
                )
                @test dropdims(var(z_samples; dims=2); dims=2) ≈ var(q_true) rtol = realtype(
                    1e-2
                )
                @test cov(z_samples; dims=2) ≈ cov(q_true) rtol = realtype(1e-2)

                z_sample_ref = Array{realtype}(undef, n_dims)
                rand!(StableRNG(1), q, z_sample_ref)

                z_sample = Array{realtype}(undef, n_dims)
                rand!(StableRNG(1), q, z_sample)
                @test z_sample_ref ≈ z_sample
            end

            @testset "rand! AbstractMatrix" begin
                z_samples = Array{realtype}(undef, n_dims, n_montecarlo)
                z_samples_ret = rand!(q, z_samples)
                @test z_samples ≈ z_samples_ret
                @test dropdims(mean(z_samples; dims=2); dims=2) ≈ mean(q_true) rtol = realtype(
                    1e-2
                )
                @test dropdims(var(z_samples; dims=2); dims=2) ≈ var(q_true) rtol = realtype(
                    1e-2
                )
                @test cov(z_samples; dims=2) ≈ cov(q_true) rtol = realtype(1e-2)

                z_samples_ref = Array{realtype}(undef, n_dims, n_montecarlo)
                rand!(StableRNG(1), q, z_samples_ref)

                z_samples = Array{realtype}(undef, n_dims, n_montecarlo)
                rand!(StableRNG(1), q, z_samples)
                @test z_samples_ref ≈ z_samples
            end
        end
    end
end

@testset "non-differentiable logpdf with non-unit scale" begin
    location = [0.2, -0.1]
    scale_diag = [2.0, 3.0]
    scale_factors = reshape([0.4, -0.3], 2, 1)
    q = LowRankGaussian(location, scale_diag, scale_factors)
    q_true = MvNormal(location, Diagonal(scale_diag .^ 2) + scale_factors * scale_factors')
    z = [0.7, -1.2]

    @test logpdf(q, z; non_differentiable=true) ≈ logpdf(q_true, z)
    @test_deprecated "`non_differntiable` is deprecated; use `non_differentiable`." logpdf(
        q, z; non_differntiable=true
    )
end

@testset "Gaussian base" begin
    location = [0.2, -0.1]
    scale_diag = [2.0, 3.0]
    scale_factors = reshape([0.4, -0.3], 2, 1)

    @test_throws ArgumentError MvLocationScaleLowRank(
        location, scale_diag, scale_factors, Laplace()
    )
end

@testset "non-unit diagonal fast density" begin
    location = [0.2, -0.1]
    scale_diag = [2.0, 3.0]
    scale_factors = reshape([0.4, -0.3], 2, 1)
    q = LowRankGaussian(location, scale_diag, scale_factors)
    q_true = MvNormal(location, Diagonal(scale_diag .^ 2) + scale_factors * scale_factors')
    z = [0.7, -1.2]

    @test logpdf(q, z; non_differentiable=true) ≈ logpdf(q_true, z)
end

@testset "negative diagonal scale" begin
    location = [0.2, -0.1]
    scale_diag = [-2.0, 3.0]
    scale_factors = reshape([0.4, -0.3], 2, 1)
    q = LowRankGaussian(location, scale_diag, scale_factors)
    q_true = MvNormal(location, Diagonal(scale_diag .^ 2) + scale_factors * scale_factors')
    z = [0.7, -1.2]

    @test entropy(q) ≈ entropy(q_true)
    @test logpdf(q, z) ≈ logpdf(q_true, z)
    @test logpdf(q, z; non_differentiable=true) ≈ logpdf(q_true, z)
end
