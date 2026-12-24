
@testset "interface ProximalLocationScaleEntropy" begin
    @testset "MvLocationScale" begin
        @testset "$(string(covtype)) $(realtype)" for covtype in [:meanfield, :fullrank],
            realtype in [Float32, Float64]

            stepsize = 1e-2
            optimizer = Descent(stepsize)

            d = 5
            μ = zeros(realtype, d)
            ϵ = sqrt(realtype(0.5))
            L = if covtype == :fullrank
                LowerTriangular(Matrix{realtype}(I, d, d))
            elseif covtype == :meanfield
                Diagonal(ones(realtype, d))
            end
            q = if covtype == :fullrank
                FullRankGaussian(μ, L)
            elseif covtype == :meanfield
                MeanFieldGaussian(μ, L)
            end

            # The proximal operator for the entropy of a location scale distribution 
            # solves the subproblem:
            #
            # argmin_{L} - logabsdet(L) + 1/(2η) norm(ab2, L - L')
            #
            # for some fixed L' with respect to L over the set of triangular matrices 
            # that have strictly positive eigenvalues.
            # 
            # The solution L to this convex program is the solution to
            #
            #     ∇logabsdet(L) = ∇ 1/(2η) norm(abs2, L - L') .
            #
            # This unit test will check that this equation is satisfied.

            params, re = Optimisers.destructure(q)
            opt_st = Optimisers.setup(optimizer, params)
            params′ = AdvancedVI.apply(
                ProximalLocationScaleEntropy(), typeof(q), opt_st, params, re
            )

            q′ = re(params′)
            scale′ = q′.scale

            grad_left = ReverseDiff.gradient(
                L_ -> first(logabsdet(LowerTriangular(reshape(L_, d, d)))), vec(scale′)
            )
            grad_right = ReverseDiff.gradient(
                L_ -> sum(abs2, reshape(L_, d, d) - L) / (2 * stepsize), vec(scale′)
            )

            @test grad_left ≈ grad_right
        end
    end
end

@testset "zero initial gradient $(rule)" for rule in [DoG(), DoWG()]
    q = MeanFieldGaussian(zeros(2), Diagonal(ones(2)))
    params, re = Optimisers.destructure(q)
    opt_st = Optimisers.setup(rule, params)
    @test AdvancedVI.apply(ProximalLocationScaleEntropy(), typeof(q), opt_st, params, re) ==
        params
end
