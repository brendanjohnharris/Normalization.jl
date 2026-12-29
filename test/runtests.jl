using TestItems
using TestItemRunner
using Normalization

@run_package_tests

@testsnippet Setup begin
    using Test
    import StatsBase as SB
    using BenchmarkTools
    using DataFrames
    using Normalization
    using Statistics
    using Unitful
    using DimensionalData
    using SparseArrays
    using Random
    import Normalization: params
end

@testitem "Aqua" begin
    using Aqua
    Aqua.test_all(Normalization; unbound_args=false) # unbound_args=true
end

@testitem "negdims" setup = [Setup] begin
    import Normalization.negdims
    X = randn(100, 200, 300)
    @test negdims(2, ndims(X)) == (1, 3)
    @test negdims(1:2, ndims(X)) == (3,)
    @test negdims([1], ndims(X)) == (2, 3)
end

@testitem "Mapdims" setup = [Setup] begin
    import Normalization.mapdims!
    _X = randn(1000, 200, 300)
    X = deepcopy(_X)
    Y = 1.0 ./ _X[:, 1, 1]
    function f!(y)
        function _f!(x)
            x^2 + y^2
        end
    end
    mapdims!(f!, X, (Y,); dims=(2, 3))
    @test X ≈ _X .^ 2 .+ Y .^ 2
end

@testitem "Mismatched sizes" setup = [Setup] begin
    x = [1.0, 2.0, 3.0]
    T = fit(Center, x)
    for z in (zeros(2), zeros(4))
        @test_throws DimensionMismatch normalize!(z, x, T)
        @test_throws DimensionMismatch denormalize!(z, x, T)
        @test all(iszero, z)
    end
    z = zeros(3, 1)
    normalize!(z, x, T)
    @test vec(z) == [-1, 0, 1]

    X = [1.0 2.0; 3.0 4.0; 5.0 9.0]
    @test_throws DimensionMismatch normalize!(zeros(2, 3), X, fit(Center, X; dims=1))
    Z = zeros(3, 2, 1)
    normalize!(Z, X, fit(Center, X; dims=1))
    @test Z[:, :, 1] == normalize(X, Center; dims=1)
end

@testitem "Constructor" setup = [Setup] begin
    p = ([0], [1])
    dims = 1
    N = @inferred ZScore(dims, p)
    @test N isa AbstractNormalization

    p = (randn(3, 3), randn(3, 3))
    dims = [1, 2]
    N = @inferred ZScore(dims, p)
    @test N isa AbstractNormalization
end

@testitem "Inverses" setup = [Setup] begin
    using InverseFunctions
    using Test
    import Normalization: zscore, sigmoid, minmax, center, unitenergy

    invnorms = [Center, UnitEnergy, ZScore, Sigmoid, MinMax]

    rand_pos() = rand() + 0.25 # keep scales away from zero
    function rand_params(invnorm)
        n = length(Normalization.estimators(invnorm))
        if n == 1
            return (rand_pos(),) # positive works for Center/UnitEnergy
        elseif n == 2
            l = randn()
            u = abs(l) + rand_pos() # always positive and > l
            return (l, u)
        else
            return rand(n)
        end
    end

    invnorms = map(invnorms) do invnorm
        Normalization.forward(invnorm)(rand_params(invnorm)...)
    end
    @static if !(Sys.ARCH in (:i686,)) # skip on x86
        @info "Testing inverses"
        InverseFunctions.test_inverse.(invnorms, randn())
    end
end

@testitem "1D normalization" setup = [Setup] begin
    # * 1D array
    _X = rand(100)
    X = copy(_X)

    @inferred ZScore{Float64}(; p=([0], [1]))
    @inferred ZScore(nothing, ([0], [1]))
    @inferred fit(ZScore, X)
    N = @inferred ZScore{Float64}()
    @inferred normalize(X, N)

    T = @inferred fit(ZScore, X)
    Y = @inferred normalize(X, T)
    @test !isnothing(T.p)
    @test length(T.p) == 2
    @test length(T.p[1]) == 1 == length(T.p[2])
    @test Y ≈ (X .- mean(X)) ./ std(X)
    D = @inferred denormalize(Y, T)
    @test D ≈ X
    @test_nowarn @inferred normalize!(X, T)
    @test X == Y
    @test_nowarn @inferred denormalize!(Y, T)
    @test Y ≈ _X
    @test eltype(Y) == eltype(_X) == eltype(T)

    T = @inferred ZScore{Float64}(; dims=2)
    @test_throws DimensionMismatch fit!(T, X)

    T = @inferred ZScore{Float64}(; dims=1)
    @test_nowarn fit!(T, X)

    T = @inferred ZScore{Float64}()
    @test_nowarn fit!(T, X; dims=1)
    @test Normalization.dims(T) == 1

    _X = rand(100)
    X = copy(_X)
    _T = deepcopy(T)
    @inferred fit!(T, X)
    Y = @inferred normalize(X, T)
    @test _T != T
    @test !isnothing(T.p)
    @test length(T.p) == 2
    @test length(T.p[1]) == 1 == length(T.p[2])
    @test Y ≈ (X .- mean(X)) ./ std(X)
    @test @inferred denormalize(Y, T) ≈ X
    @test_nowarn @inferred normalize!(X, T)
    @test X == Y
    @test_nowarn @inferred denormalize!(Y, T)
    @test Y ≈ _X
    @test eltype(Y) == eltype(_X) == eltype(T)
end

@testitem "1D half z-score normalization" setup = [Setup] begin
    # * Check this normalization is correct
    _X = abs.(randn(100000))
    X = copy(_X)
    @test mean(X) ≈ 1 * sqrt(2 / pi) rtol = 2e-2
    @test var(X) ≈ 1 - (2 / pi) rtol = 2e-2

    T = fit(HalfZScore, X)
    Y = normalize(X, T)
    @test !isnothing(params(T))
    @test length(params(T)) == 2
    @test length(params(T)[1]) == 1 == length(params(T)[2])
    @test Y ≈ X rtol = 1e-2

    _X = _X .+ 10
    X = copy(_X)
    T = fit(HalfZScore, X)
    Y = normalize(X, T)
    @test !isnothing(params(T))
    @test length(params(T)) == 2
    @test length(params(T)[1]) == 1 == length(params(T)[2])
    @test Y ≈ X .- 10 rtol = 1e-2

    @test denormalize(Y, T) ≈ X
    @test_nowarn normalize!(X, T)
    @test X == Y
    @test_nowarn denormalize!(Y, T)
    @test Y ≈ _X
    @test eltype(Y) == eltype(_X) == eltype(T)
end

@testitem "Outlier suppress" setup = [Setup] begin
    # * Check this normalization is correct
    using Statistics
    _X = abs.(randn(10000))
    X = copy(_X)
    X[1:5] .= 10000

    T = fit(OutlierSuppress, X)
    Y = normalize(X, T)
    @test !isnothing(params(T))
    @test length(params(T)) == 2
    @test length(params(T)[1]) == 1 == length(params(T)[2])
    @test all(Y[1:5] .== (std(X) * 5.0 + mean(X)))


    T = fit(Robust{OutlierSuppress}, X)
    Y = normalize(X, T)
    @test Normalization.normalization(T) isa OutlierSuppress
    @test !isnothing(params(T))
    @test length(params(T)) == 2
    @test length(params(T)[1]) == 1 == length(params(T)[2])
    @test all(Y[1:5] .< X[1:5])
    @test all(Y[1:5] .< 10)
end

@testitem "MinMaxClip" setup = [Setup] begin
    begin # * Normal data
        x = [1.0, 2.0, 3.0, 4.0]
        y1 = normalize(x, MinMax)

        N = fit(MinMaxClip, x)
        y2 = normalize(x, N)
        @test y1 == y2
        @test extrema(y2) == (0.0, 1.0)


        x = [-1.0, 5.0]
        y3 = normalize(x, N)
        @test y3 == [0.0, 1.0] # Values outside fo original range are clipped
    end

    begin # * Pathological data
        x = fill(7.0, 3)
        y1 = normalize(x, MinMax)

        N = fit(MinMaxClip, x)
        y2 = normalize(x, N)
        @test all(isnan, y1)
        @test all(==(0.5), y2)

        x = [-1.0, 8.0]
        y3 = normalize(x, N)
        @test y3 == [0.0, 1.0] # Any values other than the input data get mapped to the upper and lower bounds
    end
end

normalizations = [ZScore, Robust{ZScore}, Sigmoid, Robust{Sigmoid}, MinMax, Center, Robust{Center}, UnitEnergy, HalfZScore, Robust{HalfZScore}]
forward_normalizations = [OutlierSuppress, Robust{OutlierSuppress}]
for N in normalizations
    @testitem "$N" setup = [Setup] begin
        _X = rand(100)
        X = copy(_X)
        T = @inferred fit(N, X)
        Y = @inferred normalize(X, T)
        @test !isnothing(params(T))
        @test @inferred denormalize(Y, T) ≈ X
        @test_nowarn @inferred normalize!(X, T)
        @test X == Y
        @test_nowarn @inferred denormalize!(Y, T)
        @test Y ≈ _X

        _X = Float32.(_X)
        X = copy(_X)
        T = @inferred fit(N, X)
        Y = @inferred normalize(X, T)
        @test !isnothing(params(T))
        @test @inferred denormalize(Y, T) ≈ X
        @test_nowarn @inferred normalize!(X, T)
        @test X == Y
        @test_nowarn @inferred denormalize!(Y, T)
        @test Y ≈ _X
    end
end
for N in forward_normalizations
    @testitem "$N" setup = [Setup] begin
        @test Normalization.normalization(N) == N
        @test !isfit(N)

        _X = rand(100)
        X = copy(_X)
        T = @inferred fit(N, X)
        Y = @inferred normalize(X, T)
        @test fit(T, randn(100)) != T
        @test !isnothing(T.p)
        @test_nowarn @inferred normalize!(X, T)
        @test X == Y

        _X = Float32.(_X)
        X = copy(_X)
        T = @inferred fit(N, X)
        Y = @inferred normalize(X, T)
        @test !isnothing(T.p)
        @test_nowarn @inferred normalize!(X, T)
        @test X == Y

        @test_throws "Cannot denormalize" denormalize!(X, N; dims=1)
    end
end

@testitem "2D normalization" setup = [Setup] begin
    #* 2D array
    _X = rand(10, 5)
    X = copy(_X)

    # * ZScore a 2D array over the first dim.
    T = @inferred fit(ZScore, X, dims=1)
    Y = @inferred normalize(X, T)
    N = @inferred ZScore(X; dims=1) # Alternate syntax
    @test N(X) == Y
    @test !isnothing(T.p)
    @test length(T.p) == 2
    @test length(T.p[1]) == length(T.p[2]) == size(X, 2)
    @test Y ≈ (X .- mean(X, dims=1)) ./ std(X, dims=1)
    @test @inferred denormalize(Y, T) ≈ X
    @test_nowarn @inferred normalize!(X, T)
    @test X == Y
    @test_nowarn @inferred denormalize!(Y, T)
    @test Y ≈ _X
end

for N in normalizations
    @testitem "$N 2D" setup = [Setup] begin
        #* 2D array
        _X = rand(10, 5)
        X = copy(_X)

        T = fit(N, X; dims=1)
        Y = normalize(X, T)
        @test !isnothing(T.p)
        @test denormalize(Y, T) ≈ X
        @test_nowarn normalize!(X, T)
        @test X == Y
        @test_nowarn denormalize!(Y, T)
        @test Y ≈ _X
    end
end

@testitem "3D normalization" setup = [Setup] begin
    _X = randn(10, 10, 100)
    X = copy(_X)
    T = @inferred fit(ZScore, X, dims=3)
    Y = @inferred normalize(X, T)
    Z = copy(_X)
    for i ∈ CartesianIndices((axes(Z, 1), axes(Z, 2)))
        x = @view Z[i, :]
        x .= (x .- mean(x)) ./ std(x)
    end
    @test !isnothing(T.p)
    @test length(T.p) == 2
    @test size(T.p[1])[1:2] == size(T.p[2])[1:2] == size(X)[1:2]
    @test Y ≈ Z
    @test denormalize(Y, T) ≈ X
    @test_nowarn normalize!(X, T)
    @test X == Y
    @test_nowarn denormalize!(Y, T)
    @test Y ≈ _X

    # * Multiple dims
    X = copy(_X)
    T1 = fit(ZScore, X, dims=[2, 3])
    T = fit(ZScore, X, dims=(2, 3))
    @test all(T1.dims .== T.dims .== [2, 3])
    @test T1.p == T.p
    Y = normalize(X, T)
    Z = copy(_X)
    for i ∈ axes(Z, 1)
        x = @view Z[i, :, :]
        x .= (x .- mean(x)) ./ std(x)
    end
    @test !isnothing(T.p)
    @test length(T.p) == 2
    @test size(T.p[1])[1] == size(T.p[2])[1] == size(X)[1]
    @test Y ≈ Z
    @test denormalize(Y, T) ≈ X
    @test_nowarn normalize!(X, T)
    @test X == Y
    @test_nowarn denormalize!(Y, T)
    @test Y ≈ _X
end

@testitem "ND normalization" setup = [Setup] begin
    Nmax = 5
    for _ = 1:10
        ds = rand(2:Nmax)
        sz = rand(2:ds, ds)
        _X = rand(sz...)
        Nnorm = rand(1:Nmax÷2)
        normdims = unique(rand(1:ds, Nnorm))
        notnormdims = setdiff(1:ndims(_X), normdims)
        X = copy(_X)
        T = fit(ZScore, X, dims=normdims[randperm(length(normdims))]) # Randomize dims order
        Y = normalize(X, T)
        @test !isnothing(T.p)
        @test length(T.p) == 2
        @test size(T.p[1])[notnormdims] == size(T.p[2])[notnormdims] == size(X)[notnormdims]
        @test denormalize(Y, T) ≈ X
        @test_nowarn normalize!(X, T)
        @test X == Y
        @test_nowarn denormalize!(Y, T)
        @test Y ≈ _X
    end
end

@testitem "Sigmoid" setup = [Setup] begin
    _X = randn(10, 10, 100)
    X = copy(_X)
    T = fit(Sigmoid, X, dims=3)
    Y = normalize(X, T)
    Z = copy(_X)
    for i ∈ CartesianIndices((axes(Z, 1), axes(Z, 2)))
        x = @view Z[i, :]
        x .= 1.0 ./ (1 .+ exp.(.-(x .- mean(x)) ./ std(x)))
    end
    @test !isnothing(T.p)
    @test length(T.p) == 2
    @test size(T.p[1])[1:2] == size(T.p[2])[1:2] == size(X)[1:2]
    @test Y ≈ Z
    @test denormalize(Y, T) ≈ X
    @test_nowarn normalize!(X, T)
    @test X == Y
    @test_nowarn denormalize!(Y, T)
    @test Y ≈ _X
end

@testitem "RobustSigmoid" setup = [Setup] begin
    _X = randn(10, 10, 100)
    X = copy(_X)

    N = @inferred Normalization.Robust{Sigmoid}(X, dims=3)
    n = @inferred ZScore{Float64}(; dims=1)

    # * Preferred patterns
    N = Normalization.Robust{Sigmoid{Float64}}()
    fit!(N, X)

    N = Normalization.Robust{Sigmoid}
    T = fit(N, X, dims=3)
    Y = normalize(X, T)

    @test params(T)[1] == median(X, dims=3)
    @test params(T)[2] == mapslices(SB.iqr, X, dims=3) ./ 1.35

    Z = copy(_X)
    for i ∈ CartesianIndices((axes(Z, 1), axes(Z, 2)))
        x = @view Z[i, :]
        x .= 1.0 ./ (1 .+ exp.(.-(x .- median(x)) ./ (SB.iqr(x) ./ 1.35)))
    end
    @test !isnothing(params(T))
    @test length(params(T)) == 2
    @test size(params(T)[1])[1:2] == size(params(T)[2])[1:2] == size(X)[1:2]
    @test Y ≈ Z
    @inferred denormalize(Y, T)
    @test denormalize(Y, T) ≈ X
    @test_nowarn normalize!(X, T)
    @test X == Y
    @test_nowarn denormalize!(Y, T)
    @test Y ≈ _X
end


@testitem "RobustCenter" setup = [Setup] begin
    _X = randn(10, 10, 100)
    X = copy(_X)

    N = @inferred Normalization.Robust{Center}(X, dims=3)

    # * Preferred patterns
    N = Normalization.Robust{Center{Float64}}(; dims=nothing)
    fit!(N, X)

    N = Normalization.Robust{Center}
    T = fit(N, X, dims=3)
    Y = normalize(X, T)

    @test params(T)[1] == median(X, dims=3)

    @test !isnothing(params(T))
    @test length(params(T)) == 1
    @inferred denormalize(Y, T)
    @test denormalize(Y, T) ≈ X
    @test_nowarn normalize!(X, T)
    @test X == Y
    @test_nowarn denormalize!(Y, T)
    @test Y ≈ _X
end

@testitem "Nansafe" setup = [Setup] begin

    _X = randn(1000)
    idxs = rand(1:prod(size(_X)), 100)
    _X[idxs] .= NaN

    X = copy(_X)
    N = NaNSafe{ZScore}
    T = fit(N, X)
    Y = normalize(X, T)
    Z = copy(_X)
    Z = (Z .- mean(filter(!isnan, Z))) ./ std(filter(!isnan, Z))
    @test !isnothing(params(T))
    @test length(params(T)) == 2
    @test filter!(!isnan, Y[:]) ≈ filter!(!isnan, Z[:])
    @test filter!(!isnan, denormalize(Y, T)[:]) ≈ filter!(!isnan, X[:])
    @test_nowarn normalize!(X, T)
    @test filter!(!isnan, X[:]) == filter!(!isnan, Y[:])
    @test_nowarn denormalize!(Y, T)
    @test filter!(!isnan, Y[:]) ≈ filter!(!isnan, _X[:])

    # * 2D array
    _X = randn(100, 10)
    idxs = rand(1:prod(size(_X)), 100)
    _X[idxs] .= NaN

    @test all(!isnan, nansafe(sum)(X, dims=2))

    X = copy(_X)
    N = NaNSafe{ZScore}
    T = @test_nowarn fit(N, X; dims=2)
    Y = @test_nowarn normalize(X, T)
end

@testitem "NaNZScore" setup = [Setup] begin
    _X = randn(10, 10, 100)
    idxs = rand(1:prod(size(_X)), 100)
    _X[idxs] .= NaN
    X = copy(_X)
    T = fit(NaNSafe{ZScore}, X, dims=3)
    Y = normalize(X, T)
    Z = copy(_X)
    for i ∈ CartesianIndices((axes(Z, 1), axes(Z, 2)))
        x = @view Z[i, :]
        x .= (x .- mean(filter(!isnan, x))) ./ std(filter(!isnan, x))
    end
    @test !isnothing(params(T))
    @test length(params(T)) == 2
    @test size(params(T)[1])[1:2] == size(params(T)[2])[1:2] == size(X)[1:2]
    @test filter!(!isnan, Y[:]) ≈ filter!(!isnan, Z[:])
    @test filter!(!isnan, denormalize(Y, T)[:]) ≈ filter!(!isnan, X[:])
    @test_nowarn normalize!(X, T)
    @test filter!(!isnan, X[:]) == filter!(!isnan, Y[:])
    @test_nowarn denormalize!(Y, T)
    @test filter!(!isnan, Y[:]) ≈ filter!(!isnan, _X[:])
end

@testitem "NaNSigmoid" setup = [Setup] begin
    _X = randn(10, 10, 100)
    idxs = rand(1:prod(size(_X)), 100)
    _X[idxs] .= NaN
    X = copy(_X)
    T = fit(NaNSafe{Sigmoid}, X, dims=3)
    Y = normalize(X, T)
    Z = copy(_X)
    for i ∈ CartesianIndices((axes(Z, 1), axes(Z, 2)))
        x = @view Z[i, :]
        x .= 1.0 ./ (1 .+ exp.(.-(x .- mean(filter(!isnan, x))) ./ (std(filter(!isnan, x)))))
    end
    @test !isnothing(params(T))
    @test length(params(T)) == 2
    @test size(params(T)[1])[1:2] == size(params(T)[2])[1:2] == size(X)[1:2]
    @test filter!(!isnan, Y[:]) ≈ filter!(!isnan, Z[:])
    @test filter!(!isnan, denormalize(Y, T)[:]) ≈ filter!(!isnan, X[:])
    @test_nowarn normalize!(X, T)
    @test filter!(!isnan, X[:]) == filter!(!isnan, Y[:])
    @test_nowarn denormalize!(Y, T)
    @test filter!(!isnan, Y[:]) ≈ filter!(!isnan, _X[:])
end

@testitem "Mixed" setup = [Setup] begin
    using StatsBase
    _X = [NaN, 0.0, 0.5, 0.5, 0.5, 1.0] # ? Has iqr 0
    X = copy(_X)
    N = NaNSafe{Mixed{ZScore}}
    T = fit(N, X)
    Y = normalize(X, T)
    Z = copy(_X)
    Z = (Z .- mean(filter(!isnan, Z))) ./ std(filter(!isnan, Z))
    @test (Z.≈Y)[2:end] |> all

    _X = [NaN, 0.0, 0.5, 0.5, 1.0]
    X = copy(_X)
    N = NaNSafe{Mixed{ZScore}}
    T = fit(N, X)
    Y = normalize(X, T)
    Z = copy(_X)
    Z = (Z .- mean(filter(!isnan, Z))) ./ std(filter(!isnan, Z))
    @test (Z.≈Y)[2:end] |> !all
    @test nansafe(iqr)(Y) ≈ 1.35

    @test !isnothing(params(T))
    @test length(params(T)) == 2
end

@testitem "Unitful Normalization compat" setup = [Setup] begin
    _X = rand(100) * u"V"
    X = copy(_X)
    T = fit(ZScore, X)
    Y = normalize(X, T)
    @test !isnothing(T.p)
    @test length(T.p) == 2
    @test length(T.p[1]) == 1 == length(T.p[2])
    @test Y ≈ (X .- mean(X)) ./ std(X)
    @test eltype(X) == eltype(_X) == eltype(T)

    @test denormalize(Y, T) ≈ X

    _X = rand(100) * u"V"
    X = copy(_X)
    T = fit(UnitEnergy, X)
    Y = normalize(X, T)
    @test !isnothing(T.p)
    @test Normalization.rootenergy(Y) ≈ 1
    @test eltype(X) == eltype(_X) == eltype(T)

    @test denormalize(Y, T) ≈ X
end

@testitem "DimensionalData compat" setup = [Setup] begin
    # * 1D array
    _X = rand(100)
    _X = DimArray(_X, (Ti(1:size(_X, 1)),))
    X = copy(_X)
    T = @test_nowarn fit(ZScore, X, dims=1)
    Z = @test_nowarn normalize(X, T)
    N = @test_nowarn ZScore(X; dims=1) # Alternate syntax
    @test N(X) == Z
    @test !isnothing(T.p)
    @test length(T.p) == 2
    @test length(T.p[1]) == length(T.p[2]) == size(X, 2)
    @test Z ≈ (X .- mean(X, dims=1)) ./ std(X, dims=1)
    @test denormalize(Z, T) ≈ X
    @test_nowarn normalize!(X, T)
    @test X == Z
    @test_nowarn denormalize!(Z, T)
    @test Z ≈ _X

    #* 2D array
    _X = rand(10, 5)
    _X = DimArray(_X, (Ti(1:size(_X, 1)), Y(1:size(_X, 2))))
    X = copy(_X)

    # * ZScore a 2D array over the first dim.
    T = @test_nowarn fit(ZScore, X, dims=1)
    Z = @test_nowarn normalize(X, T)
    N = @test_nowarn ZScore(X; dims=1) # Alternate syntax
    @test N(X) == Z
    @test !isnothing(T.p)
    @test length(T.p) == 2
    @test length(T.p[1]) == length(T.p[2]) == size(X, 2)
    @test Z ≈ (X .- mean(X, dims=1)) ./ std(X, dims=1)
    @test denormalize(Z, T) ≈ X
    @test_nowarn normalize!(X, T)
    @test X == Z
    @test_nowarn denormalize!(Z, T)
    @test Z ≈ _X

    # * ZScore a 3D array over the first dim.
    _X = DimArray(randn(5, 6, 7), (Dim{:a}(1:5), Dim{:b}(1:6), Dim{:c}(1:7)))
    X = copy(_X)
    T = fit(Robust{ZScore}, X, dims=1)
    Z = normalize(X, T)
    N = Robust{ZScore}(X; dims=1)
    @test N(X) == Z
    @test !isnothing(params(T))

    _X = rand(100) * u"V"
    x = DimArray(_X, Ti((1:size(_X, 1)) .* u"s"))
    T = fit(UnitEnergy, x)
    y = normalize(x, T)
    @test !isnothing(T.p)
    @test Normalization.rootenergy(y) ≈ 1
    @test unit(eltype(y)) == unit(eltype(sqrt.(1.0 ./ lookup(x)[1])))

    @test denormalize(y, T) ≈ x
end

@testitem "Integer arrays" setup = [Setup] begin
    for x in ([1, 2, 4, 9], Int8[1, 2, 4, 9], UInt8[1, 2, 4, 9], [true, false, true, true], [1 2; 4 9]), N in (ZScore, HalfZScore, Sigmoid, MinMax, Center, UnitEnergy, UnitPower, MinMaxClip, Robust{ZScore}, Mixed{ZScore}, NaNSafe{ZScore})
        y = copy(x)
        @test @inferred(normalize(x, N)) == normalize(float(x), N)
        @test normalize(x, N; dims=1) ≈ normalize(float(x), N; dims=1) nans = true
        @test normalize(x, fit(N, float(x))) == normalize(float(x), N)
        @test x == y
    end
    @test normalize([1, 2, 3], Center) isa Vector{Float64}
    @test normalize(1:3, Center) isa Vector{Float64}
    @test normalize(1:3, Center) == [-1, 0, 1]
    @test params(fit(Robust{ZScore}, [1, 2, 4, 9])) == params(fit(Robust{ZScore}, [1.0, 2.0, 4.0, 9.0]))
    @test isequal(normalize([1, missing, 4], Center{Float64}(nothing, ([1.0],))), [0, missing, 3])
    T = Center{Int}()
    @test normalize([1, 2, 3], T) == [-1, 0, 1]
    @test params(T) == ([2],)
    T = Center{Int}()
    @test_throws MethodError normalize([1 3; 3 5], T; dims=1)
    @test !isfit(T)

    # Parameters fitted to integers do not overflow
    for x in (Int8[-100, 0, 100], [typemin(Int), 0, typemax(Int)], Int128[typemin(Int128), 0, typemax(Int128)]), N in (MinMax, NaNSafe{MinMax})
        T = fit(N, x)
        @test normalize(x, T) ≈ [0, 0.5, 1]
        @test denormalize([0, 0.5, 1], T) ≈ x
    end

    x = [1 missing; 3 4]
    @test isequal(normalize(x, fit(MinMax, x; dims=1)), [0 missing; 1 missing])

    # In place, integers are not converted
    x = [1, 2, 3]
    normalize!(x, Center)
    @test x == [-1, 0, 1]
    @test_throws InexactError normalize!([1, 2, 4], MinMax)
end

@testitem "Float32 modifiers" setup = [Setup] begin
    using Unitful
    x = Float32[1, 2, 4, 9, 16, 3]
    for N in (ZScore, Sigmoid), M in (Robust{N}, Mixed{N}, NaNSafe{Robust{N}}), X in (x, x * u"m", Union{Missing,Float32}[x...])
        T = fit(M, X)
        @test all(p -> typeof(ustrip(only(p))) == Float32, params(T))
        @test normalize(X, T) ≈ normalize(Float64.(x), M)
        @test eltype(normalize(X, T)) <: Union{Missing,Float32}
    end
end

@testitem "Short unitful arrays" setup = [Setup] begin
    using Unitful
    for n in 1:6, N in (ZScore, MinMax, Center, UnitPower, Robust{ZScore})
        x = (1.0:n) .^ 2
        @test normalize(x * u"m", N) |> ustrip ≈ normalize(collect(x), N) nans = true
    end
end

@testitem "StatsBase comparison" setup = [Setup] begin
    X = rand(1000, 50)
    Y = normalize(X, ZScore; dims=1)
    Z = SB.standardize(SB.ZScoreTransform, X; dims=1)
    @test Y ≈ Z
end

@testitem "Benchmark" setup = [Setup] begin
    println("\nNormalization.jl (in-place)")
    display(@benchmark normalize!(X, ZScore; dims=1) setup = X = rand(1000, 10000))
    println("\nNormalization.jl (out-of-place)")
    display(@benchmark normalize(X, ZScore; dims=1) setup = X = rand(1000, 10000))
    println("\nStatsBase.jl")
    display(@benchmark SB.standardize(SB.ZScoreTransform, X; dims=1) setup = X = rand(1000, 10000))
end

@testitem "DataFrames ext" setup = [Setup] begin
    using DataFrames
    _X = DataFrame(
        :A => [18.1, 19.5, 21.1],
        :B => [16.2, 17.2, 17.5],
        :C => [12.8, 13.1, 14.4],
    )

    X = copy(_X)

    # * ZScore a DataFrame over the first dim.
    T = fit(ZScore, X, dims=1)
    Z = normalize(X, T)
    @test T(X) == Z
    @test !isnothing(T.p)
    @test length(T.p) == 2
    @test length(T.p[1]) == length(T.p[2]) == size(X, 2)
    @test all(DataFrames.Tables.matrix(Z) .≈ (DataFrames.Tables.matrix(X) .- mean(DataFrames.Tables.matrix(X), dims=1)) ./ std(DataFrames.Tables.matrix(X), dims=1))
    @test denormalize(Z, T) ≈ X
    @test_nowarn normalize!(X, T)
    @test X ≈ Z
    @test_nowarn denormalize!(Z, T)
    @test Z ≈ _X

    # * ZScore a dataframe over the second dim.
    X = copy(_X)
    T = fit(ZScore, X, dims=2)
    Z = normalize(X, T)
    @test T(X) == Z
    @test !isnothing(T.p)
    @test length(T.p) == 2
    @test length(T.p[1]) == length(T.p[2]) == size(X, 1)
    @test all(DataFrames.Tables.matrix(Z) .≈ (DataFrames.Tables.matrix(X) .- mean(DataFrames.Tables.matrix(X), dims=2)) ./ std(DataFrames.Tables.matrix(X), dims=2))
    @test denormalize(Z, T) ≈ X
    @test_nowarn normalize!(X, T)
    @test X ≈ Z
    @test_nowarn denormalize!(Z, T)
    @test Z ≈ _X

    # * In-place normalization
    @test_nowarn fit!(T, X)
    Z = normalize(X, T)
    @test_nowarn normalize!(X, T)
    @test X ≈ Z
end
