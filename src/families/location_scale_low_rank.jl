
"""
    MvLocationScaleLowRank(location, scale_diag, scale_factors, dist)

Gaussian variational family with diagonal-plus-low-rank covariance.
The rank is given by `size(scale_factors, 2)`.

It represents a Gaussian distribution with the following sampling path:
```julia
  d = length(location)
  r = size(scale_factors, 2)
  u_diag = rand(dist, d)
  u_factors = rand(dist, r)
  z = scale_diag.*u_diag + scale_factors*u_factors + location
```

The base distribution `dist` must be univariate Gaussian.
"""
struct MvLocationScaleLowRank{
    D<:Union{Normal,NormalCanon},L,SD<:AbstractVector,SF<:AbstractMatrix
} <: ContinuousMultivariateDistribution
    location::L
    scale_diag::SD
    scale_factors::SF
    dist::D
end

function MvLocationScaleLowRank(
    location, scale_diag, scale_factors, dist::ContinuousDistribution
)
    throw(
        ArgumentError(
            "`MvLocationScaleLowRank` requires a Gaussian base distribution; got $(typeof(dist)).",
        ),
    )
end

Functors.@functor MvLocationScaleLowRank (location, scale_diag, scale_factors)

Base.length(q::MvLocationScaleLowRank) = length(q.location)

Base.size(q::MvLocationScaleLowRank) = size(q.location)

Base.eltype(::Type{<:MvLocationScaleLowRank{D,L,SD,SF}}) where {D,L,SD,SF} = eltype(L)

function StatsBase.entropy(q::MvLocationScaleLowRank{<:Normal})
    (; location, scale_diag, scale_factors, dist) = q
    n_dims = length(location)
    scale_diag2 = scale_diag .* scale_diag
    # `Symmetric` rather than `Hermitian`: Mooncake lacks an `rrule` for the `Hermitian` path.
    UtDinvU = Symmetric(scale_factors' * (scale_factors ./ scale_diag2))
    logdetΣ = 2 * sum(log.(abs.(scale_diag))) + logdet(I + UtDinvU)
    return n_dims * convert(eltype(location), entropy(dist)) + logdetΣ / 2
end

function StatsBase.entropy(q::MvLocationScaleLowRank)
    throw(ArgumentError("entropy is only implemented for a Normal base distribution"))
end

function Distributions.logpdf(
    q::MvLocationScaleLowRank{<:Normal},
    z::AbstractVector{<:Real};
    non_differentiable::Bool=false,
    non_differntiable::Union{Nothing,Bool}=nothing,
)
    if !isnothing(non_differntiable)
        Base.depwarn(
            "`non_differntiable` is deprecated; use `non_differentiable`.", :logpdf
        )
        non_differentiable = non_differntiable
    end

    (; location, scale_diag, scale_factors, dist) = q
    μ_base = mean(dist)
    n_dims = length(location)

    scale2chol = if non_differentiable
        # Fast O(kd^2) path (not supported by most current AD frameworks):
        scale2chol = Cholesky(LowerTriangular(diagm(abs.(scale_diag))))
        n_factors = size(scale_factors, 2)
        for k in 1:n_factors
            factor = scale_factors[:, k] # copy necessary due to in-place mutation
            lowrankupdate!(scale2chol, factor)
        end
        scale2chol
    else
        # Slow but differentiable O(d^3) path
        scale2 = Diagonal(scale_diag .* scale_diag) + scale_factors * scale_factors'
        cholesky(scale2)
    end
    z_std = z - mean(q) + scale2chol.L * Fill(μ_base, n_dims)
    return sum(Base.Fix1(logpdf, dist), scale2chol.L \ z_std) - logdet(scale2chol.L)
end

function Distributions.logpdf(
    q::MvLocationScaleLowRank, z::AbstractVector{<:Real}; kwargs...
)
    throw(ArgumentError("logpdf is only implemented for a Normal base distribution"))
end

function Distributions.rand(q::MvLocationScaleLowRank)
    (; location, scale_diag, scale_factors, dist) = q
    n_dims = length(location)
    n_factors = size(scale_factors, 2)
    u_diag = rand(dist, n_dims)
    u_fact = rand(dist, n_factors)
    return scale_diag .* u_diag + scale_factors * u_fact + location
end

function Distributions.rand(rng::AbstractRNG, q::MvLocationScaleLowRank, num_samples::Int)
    (; location, scale_diag, scale_factors, dist) = q
    n_dims = length(location)
    n_factors = size(scale_factors, 2)
    u_diag = rand(rng, dist, n_dims, num_samples)
    u_fact = rand(rng, dist, n_factors, num_samples)
    return scale_diag .* u_diag + scale_factors * u_fact .+ location
end

function Distributions._rand!(
    rng::AbstractRNG, q::MvLocationScaleLowRank, x::AbstractVecOrMat{<:Real}
)
    (; location, scale_diag, scale_factors, dist) = q

    rand!(rng, dist, x)
    x[:] = scale_diag .* x

    u_fact = rand(rng, dist, size(scale_factors, 2), size(x, 2))
    x[:, :] += scale_factors * u_fact

    return x .+= location
end

function Distributions.mean(q::MvLocationScaleLowRank)
    (; location, scale_diag, scale_factors) = q
    μ = mean(q.dist)
    return location +
           scale_diag .* Fill(μ, length(scale_diag)) +
           scale_factors * Fill(μ, size(scale_factors, 2))
end

function Distributions.var(q::MvLocationScaleLowRank)
    (; scale_diag, scale_factors) = q
    σ2 = var(q.dist)
    return σ2 *
           (scale_diag .* scale_diag + sum(scale_factors .* scale_factors; dims=2)[:, 1])
end

function Distributions.cov(q::MvLocationScaleLowRank)
    (; scale_diag, scale_factors) = q
    σ2 = var(q.dist)
    return σ2 * (Diagonal(scale_diag .* scale_diag) + scale_factors * scale_factors')
end

"""
    LowRankGaussian(μ, D, U)

Construct a Gaussian variational approximation with a diagonal plus low-rank covariance matrix.

# Arguments
- `μ::AbstractVector{T}`: Mean of the Gaussian.
- `D::Vector{T}`: Diagonal of the scale.
- `U::Matrix{T}`: Low-rank factors of the scale, where `size(U,2)` is the rank.
"""
function LowRankGaussian(μ::AbstractVector{T}, D::Vector{T}, U::Matrix{T}) where {T<:Real}
    q_base = Normal{T}(zero(T), one(T))
    return MvLocationScaleLowRank(μ, D, U, q_base)
end
