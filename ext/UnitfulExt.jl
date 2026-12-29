module UnitfulExt
using Unitful
import Normalization: AbstractModifier, normalization, _fitted, estimators, forward, _isinteger, _float, _isin, _nonnan, _estimate, _outputtype, _paramtype, _step, params, std

_isinteger(::Type{T}) where {T<:Union{Missing,Quantity{<:Integer}}} = T !== Missing
_float(x::Quantity{<:Integer}) = float(x)
_isin(v, ::Type{A}) where {T<:Integer,A<:Quantity{T}} = _isin(ustrip(unit(A), v), T)
_nonnan(x::AbstractArray{<:Quantity}) = filter(!isnan, x) # Statistics.std needs an array for quantities
_estimate(::typeof(std), x::AbstractArray{Q}) where {Q<:Union{Missing,Quantity}} = isempty(x) ? zero(Q) / 0 : std(x)
_step(T, dx::Quantity) = convert(Quantity{T}, dx)

const MaybeQuantity = Union{Missing,Quantity}
_unitparams(N, A) = map(f -> _estimate(f, fill(oneunit(float(A)), 2)), estimators(N)) # Estimators such as var change the units
_paramtype(N, X::AbstractArray{<:MaybeQuantity}, ps) = typejoin(map(eltype, ps)...)
function _paramtype(N, X::AbstractArray{A}, ps) where {A<:Quantity}
    isconcretetype(A) ? typejoin(map(typeof, _unitparams(N, A))...) : typejoin(map(eltype, ps)...)
end

# Denormalizing needs the units in the type of a fitted modifier, so Robust{ZScore} becomes Robust{ZScore{T}}
function _unitmodifier(M, X, dims, ps)
    N = _fitted(normalization(M), X, dims, ps)
    Base.typename(M).wrapper{typeof(N)}(N)
end
_fitted(M::Type{<:AbstractModifier}, X::AbstractArray{<:MaybeQuantity}, dims, ps) = _unitmodifier(M, X, dims, ps)
_fitted(M::Type{<:AbstractModifier}, X::AbstractArray{<:MaybeQuantity}, dims, ps::Tuple{Vararg{AbstractArray{T}}}) where {T} = _unitmodifier(M, X, dims, ps)

_outputtype(f, ::Type{A}, ::Type{P}, T) where {A<:MaybeQuantity,P} = _unittype(f, A, T)
_outputtype(f, ::Type{A}, ::Type{P}, T) where {A,P<:MaybeQuantity} = _unittype(f, A, T)
_outputtype(f, ::Type{A}, ::Type{P}, T) where {A<:MaybeQuantity,P<:MaybeQuantity} = _unittype(f, A, T)
function _outputtype(f::typeof(forward), ::Type{A}, ::Type{Any}, T) where {A<:Quantity}
    isconcretetype(A) ? _unittype(f, A, T, _unitparams(T, A)) : _unittype(f, A, T) # The type of T lacks the units
end
_oneunit(p::AbstractArray{P}) where {P} = oneunit(isconcretetype(nonmissingtype(P)) ? P : first(p))
_hasmissing(::AbstractArray{P}) where {P} = Missing <: P # Dispatch on P, since eltype(p) is not inferred for an abstract p
_unittype(f, A, T, ps) = typeof(one(float(A)) * unit(f(T)(ps...)(oneunit(float(A)))))
function _unittype(f, A, T)
    R = _unittype(f, A, T, map(_oneunit, params(T)))
    Missing <: A || any(_hasmissing, params(T)) ? Union{Missing,R} : R
end

end # module
