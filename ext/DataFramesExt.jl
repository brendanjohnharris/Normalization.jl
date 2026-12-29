module DataFramesExt
using DataFrames
using Normalization

import Normalization: fit!, fit, normalize, normalize!, denormalize, denormalize!, NormUnion,
                      _isinteger, _fits, _integererror, _outputtype, forward, inverse, NotFitError

function fit!(T::AbstractNormalization, Y::AbstractDataFrame; kwargs...)
    X = DataFrames.Tables.matrix(Y)
    fit!(T, X; kwargs...)
end

function fit(T::NormUnion, Y::AbstractDataFrame; kwargs...)
    X = DataFrames.Tables.matrix(Y)
    fit(T, X; kwargs...)
end

function _write!(Y, X)
    for (y, x) in zip(eachcol(Y), eachcol(X)) # Check every integer column before writing any
        _isinteger(eltype(y)) && !all(v -> _fits(eltype(y), v), x) && _integererror()
    end
    Y .= X
end

function _transform(f!, f, Y, T; kwargs...)
    X = DataFrames.Tables.matrix(Y)
    isfit(T) || (f === forward ? fit!(T, X) : NotFitError())
    A = _outputtype(f, eltype(X), T)
    Z = A == eltype(X) ? X : similar(X, A)
    f!(Z, X, T; kwargs...)
    result = if all(x -> eltype(x) == A, eachcol(Y))
        similar(Y)
    else
        mapcols(x -> similar(x, _outputtype(f, eltype(x), T)), Y)
    end
    result .= Z
end
normalize(Y::AbstractDataFrame, T::AbstractNormalization; kwargs...) = _transform(normalize!, forward, Y, T; kwargs...)
denormalize(Y::AbstractDataFrame, T::AbstractNormalization) = _transform(denormalize!, inverse, Y, T)

function normalize!(Y::AbstractDataFrame, T::NormUnion; kwargs...)
    X = DataFrames.Tables.matrix(Y)
    normalize!(X, T; kwargs...)
    _write!(Y, X)
    return nothing
end

function denormalize!(Y::AbstractDataFrame, T::AbstractNormalization; kwargs...)
    X = DataFrames.Tables.matrix(Y)
    denormalize!(X, T; kwargs...)
    _write!(Y, X)
    return nothing
end

(T::AbstractNormalization)(X::AbstractDataFrame) = normalize(X, T)

end # module
