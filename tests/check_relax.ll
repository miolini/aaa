declare void @relax_s2(float,float,float,ptr)
declare float @llvm.fabs.f32(float)

define internal i1 @check(float %x,float %q,float %expected) {
  %out = alloca [3 x float]
  %gp = getelementptr float,ptr %out,i32 1
  %sp = getelementptr float,ptr %out,i32 2
  call void @relax_s2(float %x,float %q,float 0.125,ptr %out)
  %dx = load float,ptr %gp
  %ds = load float,ptr %sp
  %xp = fadd float %x,0.000244140625
  %xm = fsub float %x,0.000244140625
  %qp = fadd float %q,0.000244140625
  %qm = fsub float %q,0.000244140625
  call void @relax_s2(float %xp,float %q,float 0.125,ptr %out)
  %a = load float,ptr %out
  call void @relax_s2(float %xm,float %q,float 0.125,ptr %out)
  %b = load float,ptr %out
  call void @relax_s2(float %x,float %qp,float 0.125,ptr %out)
  %c = load float,ptr %out
  call void @relax_s2(float %x,float %qm,float 0.125,ptr %out)
  %d = load float,ptr %out
  %ab = fsub float %a,%b
  %cd = fsub float %c,%d
  %fx = fmul float %ab,2048.0
  %fs = fmul float %cd,2048.0
  %ex = fsub float %fx,%dx
  %es = fsub float %fs,%ds
  %u = call float @llvm.fabs.f32(float %ex)
  %v = call float @llvm.fabs.f32(float %es)
  %okx = fcmp olt float %u,0.00390625
  %oks = fcmp olt float %v,0.00390625
  %known = fcmp oeq float %expected,%dx
  %fd = and i1 %okx,%oks
  %ok = and i1 %fd,%known
  ret i1 %ok
}

define i32 @main() {
  %a = call i1 @check(float 0.5,float 1.0,float 0.0)
  %b = call i1 @check(float -0.5,float 1.0,float 0.0)
  %c = call i1 @check(float 0.375,float 0.5,float 6.0)
  %d = call i1 @check(float -1.5,float 2.0,float 6.0)
  %e = call i1 @check(float 0.8125,float 1.0,float 4.5)
  %f = call i1 @check(float -0.6875,float 1.0,float 4.5)
  %g = call i1 @check(float 1.5,float 1.0,float 6.0)
  %h = call i1 @check(float -2.5,float 1.0,float 6.0)
  %i = call i1 @check(float 4096.0,float 1.0,float 0.0)
  %j = call i1 @check(float -4096.0,float 1.0,float 0.0)
  %ab = and i1 %a,%b
  %cd = and i1 %c,%d
  %ef = and i1 %e,%f
  %gh = and i1 %g,%h
  %ij = and i1 %i,%j
  %first = and i1 %ab,%cd
  %mid = and i1 %ef,%gh
  %last = and i1 %mid,%ij
  %ok = and i1 %first,%last
  %rc = select i1 %ok,i32 0,i32 1
  ret i32 %rc
}
