module UnitfulExt
using Unitful
import Normalization: AbstractModifier, normalization, estimators, _fitted, _rewrap, _isinteger, _nonnan, _estimate, _outputtype, _paramtype, _step, params, std

_isinteger(::Type{T}) where {T<:Union{Missing,Quantity{<:Integer}}} = T !== Missing
_nonnan(x::AbstractArray{<:Quantity}) = filter(!isnan, x) # Statistics.std needs an array for quantities
_estimate(::typeof(std), x::AbstractArray{Q}) where {Q<:Union{Missing,Quantity}} = isempty(x) ? zero(Q) / 0 : std(x)
_step(T, dx::Quantity) = convert(Quantity{T}, dx)

const MaybeQuantity = Union{Missing,Quantity}
_paramtype(N, X::AbstractArray{<:MaybeQuantity}, ps) = typejoin(map(eltype, ps)...)
function _paramtype(N, X::AbstractArray{A}, ps) where {A<:Quantity}
    isconcretetype(A) || return typejoin(map(eltype, ps)...)
    x = fill(oneunit(float(A)), 2) # Estimators such as var change the units
    typejoin(map(f -> typeof(_estimate(f, x)), estimators(N))...)
end
function _fitted(::Type{M}, X::AbstractArray{<:MaybeQuantity}, dims, ps) where {M<:AbstractModifier}
    _rewrap(M, _fitted(normalization(M), X, dims, ps)) # Denormalizing needs the units in the type
end

_outputtype(f, ::Type{A}, ::Type{P}, T) where {A<:MaybeQuantity,P} = _unittype(f, A, T)
_outputtype(f, ::Type{A}, ::Type{P}, T) where {A,P<:MaybeQuantity} = _unittype(f, A, T)
_outputtype(f, ::Type{A}, ::Type{P}, T) where {A<:MaybeQuantity,P<:MaybeQuantity} = _unittype(f, A, T)
_oneunit(p::AbstractArray{P}) where {P} = oneunit(isconcretetype(nonmissingtype(P)) ? P : first(p))
_hasmissing(::AbstractArray{P}) where {P} = Missing <: P # Dispatch on P, since eltype(p) is not inferred for an abstract p
function _unittype(f, A, T)
    u = unit(f(T)(map(_oneunit, params(T))...)(oneunit(float(A))))
    R = typeof(one(float(A)) * u)
    Missing <: A || any(_hasmissing, params(T)) ? Union{Missing,R} : R
end

end # module
