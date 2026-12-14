// saturation
        %regular = arith.constant 0.75 : f32
        %limit = arith.constant 15.999755859375 : f32
        %saturated = arith.cmpf oge, %qs, %limit : f32
        %wide = arith.constant 1.1875 : f32
        %deadzone = arith.select %saturated, %wide, %regular : f32
// center
    %quadratic = arith.cmpf oeq, %loss_weight, %noGain : f32
    %sharpen = arith.andi %fit, %boost : i1
    %measure = arith.andi %sharpen, %quadratic : i1
// green
              %grawTarget = arith.addf %gtarget, %geffect : vector<6xf32>
              %gunit = arith.constant dense<1.0> : vector<6xf32>
              %gabsTarget = math.absf %grawTarget : vector<6xf32>
              %gdiffTarget = arith.subf %gabsTarget, %gunit : vector<6xf32>
              %gzeroTarget = arith.constant dense<0.0> : vector<6xf32>
              %gextraTarget = arith.maximumf %gdiffTarget, %gzeroTarget : vector<6xf32>
              %gstrength = arith.constant dense<16.0> : vector<6xf32>
              %gscaledTarget = arith.mulf %gextraTarget, %gstrength : vector<6xf32>
              %gdenTarget = arith.addf %gunit, %gscaledTarget : vector<6xf32>
              %gtailTarget = arith.divf %gextraTarget, %gdenTarget : vector<6xf32>
              %gboundTarget = arith.addf %gunit, %gtailTarget : vector<6xf32>
              %gsignedTarget = math.copysign %gboundTarget, %grawTarget : vector<6xf32>
              %goutTarget = arith.cmpf ogt, %gabsTarget, %gunit : vector<6xf32>
              %norm = arith.select %goutTarget, %gsignedTarget, %grawTarget : vector<6xi1>, vector<6xf32>
// blue
              %brawTarget = arith.addf %btarget, %beffect : vector<4xf32>
              %bunit = arith.constant dense<1.0> : vector<4xf32>
              %babsTarget = math.absf %brawTarget : vector<4xf32>
              %bdiffTarget = arith.subf %babsTarget, %bunit : vector<4xf32>
              %bzeroTarget = arith.constant dense<0.0> : vector<4xf32>
              %bextraTarget = arith.maximumf %bdiffTarget, %bzeroTarget : vector<4xf32>
              %bstrength = arith.constant dense<16.0> : vector<4xf32>
              %bscaledTarget = arith.mulf %bextraTarget, %bstrength : vector<4xf32>
              %bdenTarget = arith.addf %bunit, %bscaledTarget : vector<4xf32>
              %btailTarget = arith.divf %bextraTarget, %bdenTarget : vector<4xf32>
              %bboundTarget = arith.addf %bunit, %btailTarget : vector<4xf32>
              %bsignedTarget = math.copysign %bboundTarget, %brawTarget : vector<4xf32>
              %boutTarget = arith.cmpf ogt, %babsTarget, %bunit : vector<4xf32>
              %unorm = arith.select %boutTarget, %bsignedTarget, %brawTarget : vector<4xi1>, vector<4xf32>
// red
              %rrawTarget = arith.addf %rtarget, %reffect : vector<4xf32>
              %runit = arith.constant dense<1.0> : vector<4xf32>
              %rabsTarget = math.absf %rrawTarget : vector<4xf32>
              %rdiffTarget = arith.subf %rabsTarget, %runit : vector<4xf32>
              %rzeroTarget = arith.constant dense<0.0> : vector<4xf32>
              %rextraTarget = arith.maximumf %rdiffTarget, %rzeroTarget : vector<4xf32>
              %rstrength = arith.constant dense<16.0> : vector<4xf32>
              %rscaledTarget = arith.mulf %rextraTarget, %rstrength : vector<4xf32>
              %rdenTarget = arith.addf %runit, %rscaledTarget : vector<4xf32>
              %rtailTarget = arith.divf %rextraTarget, %rdenTarget : vector<4xf32>
              %rboundTarget = arith.addf %runit, %rtailTarget : vector<4xf32>
              %rsignedTarget = math.copysign %rboundTarget, %rrawTarget : vector<4xf32>
              %routTarget = arith.cmpf ogt, %rabsTarget, %runit : vector<4xf32>
              %vnorm = arith.select %routTarget, %rsignedTarget, %rrawTarget : vector<4xi1>, vector<4xf32>
