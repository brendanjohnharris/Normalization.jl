module DimensionalDataExt
using DimensionalData
using Normalization
import Normalization: __mapdims!, rootenergy
import DimensionalData: Dimension

function Normalization._mapdims!(zs::Slices{<:AbstractDimArray}, f, xs::Slices{<:AbstractDimArray}, ys::NTuple{N,<:AbstractArray}) where {N}
    @sync Threads.@threads for i in eachindex(xs) #
        y = ntuple((j -> @inbounds ys[j][i]), Val(N)) # Extract parameters for nth slice
        __mapdims!(parent(zs[i]), f, parent(xs[i]), y)
    end
end

# * Unit energy for regular dim arrays
const RegularIndex = Dimensions.Sampled{T,R} where {T,R<:AbstractRange}
const RegularDims = Tuple{Vararg{D}} where {T<:RegularIndex,D<:Dimension{T}}
const RegularArray = AbstractDimArray{T,N,S} where {T,N,S<:RegularDims}

Normalization._fitted(::Type{UnitEnergy}, X::RegularArray, dims, ps) = UnitEnergy(dims, ps) # The sampling interval can carry units
function Normalization._nanestimate(::typeof(rootenergy), x::RegularArray)
    rootenergy(map(v -> isnan(v) ? zero(v) : v, x)) # Filtering would drop the sampling interval
end
function rootenergy(x::RegularArray)
    dx = map(step, lookup(x)) |> prod # Total step element volume
    T = Normalization._scalartype(x)
    s = isempty(x) ? sum(map(Normalization.square, x)) : sum(Normalization.square ∘ Normalization._float, x)
    sqrt(s * Normalization._step(T, dx))
end
end # module
