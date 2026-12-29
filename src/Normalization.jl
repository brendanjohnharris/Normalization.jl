#! format: off
module Normalization

import LinearAlgebra:   normalize,
                        normalize!
import StatsAPI: fit, fit!, params
import InverseFunctions: inverse, square

export  fit,
        fit!,
        isfit,
        params,
        normalize!,
        normalize,
        denormalize!,
        denormalize,
        AbstractNormalization,
        @_Normalization

"""
    AbstractNormalization
Abstract type for normalizations.

## Constructors
You can work with `AbstractNormalization`s as either types or instances. The type approach
is useful for concise code, whereas the instance approach is useful for performant
mutations.
In the examples below we use the `ZScore` normalization, but the same syntax applies to all
`Normalization`s.

### Fit to a type
```julia
X = randn(100, 10)
N = fit(ZScore, X; dims=nothing) # Infer the parameter type
N = fit(ZScore{Float32}, X; dims=nothing) # eltype set to Float32
N isa AbstractNormalization && N isa ZScore # Returns a concrete AbstractNormalization
```

### Fit to an instance
```julia
X = randn(100, 10)
N = ZScore{Float64}(; dims=2) # Initializes with empty parameters
N isa AbstractNormalization && N isa ZScore # Returns a concrete AbstractNormalization
!isfit(N)

fit!(N, X; dims=1) # Fit normalization in-place, and update the `dims`
Normalization.dims(N) == 1
```

## Normalization and denormalization
With a fit normalization, there are two approaches to normalizing data: in-place and
out-of-place.
```julia
_X = copy(X)
normalize!(_X, N) # Normalizes in-place, updating _X
Y = normalize(X, N) # Normalizes out-of-place, returning a new array
normalize(X, ZScore; dims=1) # For convenience, fits and then normalizes
```
Integer inputs use `float(eltype(X))` by default. Float32 inputs keep Float32 precision.
For integer data, use `normalize(X, N)` or supply a floating-point destination to `normalize!(Y, X, N)`.
An integer destination throws an error, and stays unchanged, unless every result is an integer.

For most normalizations, there is a corresponding denormalization that
transforms data to the original space.
```julia
Z = denormalize(Y, N) # Denormalizes out-of-place, returning a new array
Z ≈ X
denormalize!(Y, N) # Denormalizes in-place, updating Y
```

## Properties and traits
### Type traits
- `Normalization.estimators(N::Union{<:AbstractNormalization,Type{<:AbstractNormalization}})` returns the estimators of `N` as a tuple of functions
- `Normalization.forward(N::Union{<:AbstractNormalization,Type{<:AbstractNormalization}})` returns the formula of the normalization, as a function of its parameters, one number from each estimator (e.g. `Normalization.forward(ZScore)(𝜇, 𝜎)` is x -> (x - 𝜇) / 𝜎)
- `Normalization.inverse(N::Union{<:AbstractNormalization,Type{<:AbstractNormalization}})` returns the inverse formula in the same way: `Normalization.inverse(N)(ps...)` is `Normalization.forward(N)(ps...) |> InverseFunctions.inverse`. `OutlierSuppress` and `MinMaxClip` have no inverse.
- `eltype(N::Union{<:AbstractNormalization,Type{<:AbstractNormalization}})` returns the eltype of the normalization parameters

### Concrete properties
- `Normalization.dims(N::<:AbstractNormalization)` returns the dimensions of the normalization. The dimensions are determined by `dims` and correspond to the mapped slices of the input array.
- `params(N::<:AbstractNormalization)` returns the parameters of `N` as a tuple of arrays. The dimensions of arrays are the complement of `dims`.
- `isfit(N::<:AbstractNormalization)` checks if all parameters are non-empty

"""
abstract type AbstractNormalization{T} end
const NormUnion = Union{<:AbstractNormalization, Type{<:AbstractNormalization}}

function forward end
macro _Normalization(name, 𝑝, 𝑓)
    quote
        mutable struct $(esc(name)){T} <: AbstractNormalization{T}
            dims
            p::NTuple{length($(esc(𝑝))), AbstractArray{T}}
        end
        Normalization.estimators(::Type{N}) where {N<:$(esc(name))} = $(esc(𝑝))
        Normalization.forward(::Type{N}) where {N<:$(esc(name))} = $(esc(𝑓))
    end
end
(::Type{N})(; dims = nothing, p = ntuple(_->Vector{T}(), length(estimators(N)))) where {T, N<:AbstractNormalization{T}} = N(dims, p);

# * Interface traits
estimators(::N) where {N<:AbstractNormalization} = estimators(N)
function inverse(::Type{N}) where {N<:AbstractNormalization}
    function _inverse(ps...,)
        inverse(forward(N)(ps...))
    end
end
forward(::N) where {N<:AbstractNormalization} = forward(N)
inverse(::N) where {N<:AbstractNormalization} = inverse(N)
normalization(::Type{N}) where {N<:AbstractNormalization} = N
Base.eltype(::AbstractNormalization{T}) where {T} = T
Base.eltype(::Type{<:AbstractNormalization{T}}) where {T} = T
isfit(::Type{N}) where {N<:AbstractNormalization} = false

# * Interface properties
dims(N::AbstractNormalization) = N.dims
params(N::AbstractNormalization) = N.p
normalization(N::AbstractNormalization) = N
isfit(T::AbstractNormalization) = !all(isempty, params(T))

# * Mutators
function dims!(N::AbstractNormalization, ds)
    normalization(N).dims = ds
end
function params!(N::AbstractNormalization, ps)
    all(x->x==ps[1], length.(ps)) && error("Inconsistent parameter dimensions")
    normalization(N).p = ps
end

function __mapdims!(z, f, x, y)
    @inbounds map!(f(map(only, y)...), z, x)
end
function _mapdims!(zs::Slices{<:AbstractArray}, f, xs::Slices{<:AbstractArray}, ys::NTuple{N, <:AbstractArray}) where {N}
    @sync Threads.@threads for i in eachindex(xs) #
        y = ntuple((j -> @inbounds ys[j][i]), Val(N)) # Extract parameters for nth slice
        __mapdims!(zs[i], f, xs[i], y)
    end
end

# * Integer destinations: check every result before writing any, without a temporary array
_fits(A, v) = ismissing(v) ? Missing <: A : _isin(v, nonmissingtype(A))
_isin(v, ::Type{A}) where {A} = isinteger(v) && (A <: BigInt || !isconcretetype(A) || typemin(A) <= v <= typemax(A))
_integererror() = throw(ArgumentError("Some results do not fit in an integer array. Convert the array with `float(x)` first, or use `normalize(x, N)`, which returns a new array."))
function _checkinteger(::Type{A}, f, x, ys) where {A}
    slices = CartesianIndices(first(ys)) # Parameters have size 1 along normalized dimensions
    for i in slices
        g = f(map(y -> y[i], ys)...)
        js = CartesianIndices(map((j, m, n) -> m == n ? (j:j) : (1:n), Tuple(i), size(slices), size(x)))
        all(j -> _fits(A, g(x[j])), js) || _integererror()
    end
end

function mapdims!(z, f, x::AbstractArray{T, n}, y; dims) where {T, n}
    size(z) == size(x) || throw(DimensionMismatch("Input and output sizes must match"))
    isnothing(dims) && (dims = 1:n)
    all(<=(n), dims) || error("A chosen dimension is greater than the number of dimensions of the reference array")
    unique(dims) == [dims...] || error("Repeated dimensions")
    all(all(size.(y, i) .== 1) for i ∈ dims) || error("Inconsistent dimensions; dimensions $dims must have size 1")

    negs = negdims(dims, n)
    all(all(size(x, i) .== size.(y, i)) for i ∈ negs) || error("Inconsistent dimensions; dimensions $negs must have size $(size(x)[collect(negs)])")
    _isinteger(eltype(z)) && _checkinteger(eltype(z), f, x, y)
    isempty(negs) && return __mapdims!(z, f, x, y) # ? Shortcut for global normalisation

    xs = eachslice(x; dims=negs)
    zs = eachslice(z; dims=negs)
    ys = eachslice.(y; dims=negs)
    _mapdims!(zs, f, xs, ys)
end

# * mapdims! with same input & output
mapdims!(f, x, y; kwargs...) = mapdims!(x, f, x, y; kwargs...)

# * Fitting
reshape(args...; kwargs...) = Base.reshape(args...; kwargs...)
reshape(x::Number, dims...) = reshape([x], dims...)
negdims(dims, n) = filter(i -> !(i in dims), ntuple(identity, n))
@inline function dimparams(dims, X)
    nd = ndims(X)
    if dims === nothing
        dims = collect(1:nd)
    else
        (isempty(dims) || maximum(dims) ≤ nd) ||
            throw(DimensionMismatch("Chosen dimension is greater than ndims(X)=$nd"))
    end
    sz  = size(X)
    flag = ntuple(i -> 0, nd)
    for d in dims
        @inbounds flag = Base.setindex(flag, 1, d)
    end
    nps = ntuple(i -> (flag[i] == 1 ? 1 : sz[i]), nd)

    return dims, nps
end

_isinteger(::Type{T}) where {T} = T <: Union{Missing,Integer} && T !== Missing
_floattype(A) = _isinteger(A) ? float(A) : A
_scalartype(x) = eltype(x) === Any ? Float64 : typeof(float(real(one(eltype(x)))))
_estimate(f, x) = f(x)
_float(x) = x
_float(x::Integer) = float(x)

function _estimates(T, X, dims)
    dims, nps = dimparams(dims, X)
    Xs = eachslice(X; dims=negdims(dims, ndims(X)), drop=false)
    return dims, _estimates(estimators(T), Xs, nps)
end
function _estimates(fs::Tuple, Xs::Slices, nps)
    map(fs) do f
        p = reshape(map(x -> _estimate(f, x), Xs), nps...)
        _isinteger(eltype(p)) ? float(p) : p # Such as the minimum of integers
    end
end

function fit!(T::AbstractNormalization, X::AbstractArray{A}; dims=Normalization.dims(T)) where {A}
    eltype(T) in (A, Any) || _isinteger(A) || throw(TypeError(:fit!, "Normalization", eltype(T), X))
    dims, ps = _estimates(T, X, dims)
    params!(T, ps)
    dims!(T, dims)
    nothing
end

_paramtype(N, X, ps) = _floattype(eltype(X))
_fitted(::Type{N}, X, dims, ps) where {N<:AbstractNormalization} = N{_paramtype(N, X, ps)}(dims, ps)
_fitted(::Type{N}, X, dims, ps) where {T,N<:AbstractNormalization{T}} = N(dims, ps)
function fit(::Type{N}, X::AbstractArray; dims=nothing) where {N<:AbstractNormalization}
    dims, ps = _estimates(N, X, dims)
    _fitted(N, X, dims, ps)
end
fit(N::AbstractNormalization, X::AbstractArray{A}; dims=Normalization.dims(N)) where {A} = fit(typeof(N), X; dims)

# * Normalizations
function normalize!(Z::AbstractArray, X::AbstractArray, T::AbstractNormalization)
    dims = Normalization.dims(T)
    isfit(T) || fit!(T, X; dims)
    mapdims!(Z, forward(T), X, params(T); dims)
    return nothing
end
function normalize!(Z, X, ::Type{𝒯}; kwargs...) where {𝒯 <: AbstractNormalization}
    normalize!(Z, X, fit(𝒯, X; kwargs...))
end
normalize!(X, T::NormUnion; kwargs...) = normalize!(X, X, T; kwargs...)

_outputtype(f, A, T) = _outputtype(f, A, eltype(typeof(T)), T) # From the type, for inference
_outputtype(f, A, P, T) = _floattype(A)
function normalize(X::AbstractArray{A}, T::AbstractNormalization; kwargs...) where {A}
    isfit(T) || fit!(T, X) # The output type can depend on the units of the parameters
    Y = similar(X, _outputtype(forward, A, T))
    normalize!(Y, X, T; kwargs...)
    return Y
end
function normalize(X, ::Type{𝒯}; kwargs...) where {𝒯 <: AbstractNormalization}
    normalize(X, fit(𝒯, X; kwargs...))
end

NotFitError() = error("Cannot denormalize with a normalization that has not been fitted")
function denormalize!(Z::AbstractArray, X::AbstractArray, T::AbstractNormalization)
    isfit(T) || NotFitError()
    mapdims!(Z, inverse(T), X, params(T); dims=Normalization.dims(T))
    return nothing
end
function denormalize!(Z, X,::Type{𝒯}; dims=nothing) where {𝒯 <: AbstractNormalization}
    NotFitError()
end
denormalize!(X, T::NormUnion; kwargs...) = denormalize!(X, X, T; kwargs...)
function denormalize(X::AbstractArray{A}, T::AbstractNormalization) where {A}
    isfit(T) || NotFitError()
    Y = similar(X, _outputtype(inverse, A, T))
    denormalize!(Y, X, T)
    return Y
end
function denormalize(X, args...)
    Y = copy(X)
    denormalize!(Y, args...)
    return Y
end

# * Additional constructors
(::Type{𝒯})(X::AbstractArray; dims=nothing) where {𝒯<:AbstractNormalization} = fit(𝒯, X; dims)
(T::AbstractNormalization)(X::AbstractArray{A}) where {A} = normalize(X, T)

include("Normalizations.jl")
include("Modifiers.jl")

end
