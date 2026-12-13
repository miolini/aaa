// The first +1 is lost in f32. A tree or wider accumulation can change
// the residual. Check each width used by the joint and RGB kernels.
module {
  func.func @check_order(%data: memref<24xf32>) -> i32 {
    %z = arith.constant 0 : index
    %one = arith.constant 1.0 : f32
    %v4 = vector.load %data[%z] : memref<24xf32>, vector<4xf32>
    %s4 = vector.reduction <add>, %v4 : vector<4xf32> into f32
    %c4 = arith.cmpf oeq, %s4, %one : f32
    %v6 = vector.load %data[%z] : memref<24xf32>, vector<6xf32>
    %s6 = vector.reduction <add>, %v6 : vector<6xf32> into f32
    %c6 = arith.cmpf oeq, %s6, %one : f32
    %v10 = vector.load %data[%z] : memref<24xf32>, vector<10xf32>
    %s10 = vector.reduction <add>, %v10 : vector<10xf32> into f32
    %c10 = arith.cmpf oeq, %s10, %one : f32
    %v24 = vector.load %data[%z] : memref<24xf32>, vector<24xf32>
    %s24 = vector.reduction <add>, %v24 : vector<24xf32> into f32
    %c24 = arith.cmpf oeq, %s24, %one : f32
    %a = arith.andi %c4, %c6 : i1
    %b = arith.andi %c10, %c24 : i1
    %ok = arith.andi %a, %b : i1
    %true = arith.constant true
    %bad = arith.xori %ok, %true : i1
    %status = arith.extui %bad : i1 to i32
    return %status : i32
  }
}
