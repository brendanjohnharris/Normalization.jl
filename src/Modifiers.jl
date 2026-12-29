export AbstractModifier, Robust, nansafe, NaNSafe, Mixed

# * Modifiers
"""
    AbstractModifier{N<:AbstractNormalization} <: AbstractNormalization{eltype(N)}

Abstract type for modifiers that wrap an existing normalization, altering its behavior (for
example, by making it robust to outliers or NaN-safe).

## Interface
Any concrete modifier type `Modifier <: AbstractModifier` (such as `Robust`, `Mixed`, or
`NaNSafe`) can be applied to a concrete normalization type `Normalization <:
AbstractNormalization`:
```julia
N = Modifier{Normalization} # A combined type with a free `eltype` of `Any`
N = Modifier{Normalization{Float64}} # A concrete `eltype` of `Float64`
```
All `AbstractNormalization` constructors and traits are then defined for `AbstractModifier` types.
"""
abstract type AbstractModifier{N<:AbstractNormalization} <: AbstractNormalization{eltype(N)} end
normalization(N::AbstractModifier) = N.normalization
normalization(::Type{M}) where {N<:AbstractNormalization,M<:AbstractModifier{N}} = N
Base.eltype(M::AbstractModifier) = eltype(normalization(M))
Base.eltype(::Type{M}) where {M<:AbstractModifier} = eltype(normalization(M))
dims(N::AbstractModifier) = N |> normalization |> dims
params(N::AbstractModifier) = N |> normalization |> params
dims!(M::AbstractModifier, ds) = dims!(normalization(M), ds)
function params!(M::AbstractModifier{N}, ps) where {N}
    if eltype(M) === Any
        M.normalization = N(dims(M), ps)
    else
        params!(normalization(M), ps)
    end
end
_fitted(::Type{M}, X, dims, ps) where {M<:AbstractModifier} = M(_fitted(normalization(M), X, dims, ps))
_fitted(::Type{M}, X, dims, ps::Tuple{Vararg{AbstractArray{T}}}) where {T,M<:AbstractModifier} = M(dims, ps)
forward(::Type{N}) where {N<:AbstractModifier} = N |> normalization |> forward
estimators(::Type{ℳ}) where {ℳ<:AbstractModifier} = error("Estimators undefined for $ℳ")

function (::Type{M})(dims, p::Tuple{Vararg{A}}) where {T,M<:AbstractModifier,A<:AbstractArray{T}}
    all(x -> size(x) == size(first(p)), p) || error("Inconsistent parameter dimensions")
    norm = normalization(M)(dims, p) # * Should cascade for nested modifiers
    return M(norm)
end
function (::Type{M})(; dims=nothing) where {M<:AbstractModifier}
    T = eltype(M)
    p = ntuple(_ -> Vector{T}(), length(estimators(M)))
    norm = normalization(M)(dims, p) # * Should cascade for nested modifiers
    return M(norm)
end

"""
    Robust{N<:AbstractNormalization} <: AbstractModifier{N}

A modifier type that wraps an existing normalization and replaces its estimators with robust statistics.

`Robust` replaces the mean with the median and the standard deviation with the interquartile range (IQR, divided by 1.35 so that it matches the standard deviation for normally distributed data). This makes the normalization more robust to outliers.

"""
mutable struct Robust{N<:AbstractNormalization} <: AbstractModifier{N}
    normalization::N
    Robust{N}(norm::N) where {N<:AbstractNormalization} = new{N}(norm)
end

function _iqr(x)
    T = _scalartype(x)
    l, u = quantile(x, (T(0.25), T(0.75)))
    (u - l) / T(1.35)
end

robust(::typeof(mean)) = median
robust(::typeof(std)) = _iqr # * Can define other robust methods if needed
estimators(::Type{T}) where {N,T<:Robust{N}} = robust.(estimators(N))

"""
    Mixed{N<:AbstractNormalization} <: AbstractModifier{N}

A modifier type that wraps an existing normalization and replaces its estimators with a mixture of robust and classical statistics.

`Mixed` uses the median instead of the mean if the interquartile range (IQR) is nonzero, otherwise it falls back to the mean. For the standard deviation, it uses the IQR (divided by 1.35) if nonzero, otherwise it falls back to the standard deviation. This makes the normalization robust to outliers while still using classical estimators when the data is degenerate.
"""
mutable struct Mixed{N<:AbstractNormalization} <: AbstractModifier{N}
    normalization::N
    Mixed{N}(norm::N) where {N<:AbstractNormalization} = new{N}(norm)
end
mixed(::typeof(mean)) = x -> iszero(_iqr(x)) ? mean(x) : median(x)
function mixed(::typeof(std))
    function _mixed(x)
        𝜎 = _iqr(x)
        iszero(𝜎) ? std(x) : 𝜎
    end
end
estimators(::Type{T}) where {N,T<:Mixed{N}} = mixed.(estimators(N))

"""
    NaNSafe{N<:AbstractNormalization} <: AbstractModifier{N}

A modifier type that wraps an existing normalization and replaces its estimators with NaN-safe versions.

`NaNSafe` modifies the estimators of the underlying normalization so that they ignore any `NaN` values in the input data.
"""
mutable struct NaNSafe{N<:AbstractNormalization} <: AbstractModifier{N}
    normalization::N
    NaNSafe{N}(norm::N) where {N<:AbstractNormalization} = new{N}(norm)
end

_nonnan(x) = Iterators.filter(!isnan, x)
_nonnan(x::AbstractArray{Union{Missing,T}}) where {T} = filter(v -> isnan(v) !== true, x)
_nanestimate(f, x) = _estimate(f, _nonnan(x))
function nansafe(f)
    _apply(slice) = _nanestimate(f, slice)
    function g(x; dims=nothing)
        if isnothing(dims)
            return _apply(x)
        else
            dims = negdims(dims, ndims(x))
            return map(_apply, eachslice(x; dims))
        end
    end
end

estimators(::Type{T}) where {N,T<:NaNSafe{N}} = nansafe.(estimators(N))

_rewrap(::Type{M}, norm) where {M<:AbstractModifier} = M(norm)
_rewrap(::Type{<:Robust}, norm) = Robust{typeof(norm)}(norm)
_rewrap(::Type{<:Mixed}, norm) = Mixed{typeof(norm)}(norm)
_rewrap(::Type{<:NaNSafe}, norm) = NaNSafe{typeof(norm)}(norm)
