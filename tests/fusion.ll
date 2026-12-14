@scan = private constant [32 x i8] c"%lf %lf %lf %lf %lf %lf %lf %lf\00"
@out = private constant [67 x i8] c"%.12g\09%.12g\09%.12g\09%.12g\09%.12g\09%.12g\09%.12g\09%.12g\09%.12g\09%.12g\09%.12g\0A\00"
declare i32 @scanf(ptr,...)
declare i32 @printf(ptr,...)
declare i1 @llvm.is.fpclass.f64(double,i32 immarg)
define i32 @main(){
entry:
  %pbase = alloca double
  %pf = alloca double
  %pm = alloca double
  %pmf = alloca double
  %pc = alloca double
  %pcf = alloca double
  %pcm = alloca double
  %ptotal = alloca double
  br label %read
read:
  %n = call i32 (ptr,...) @scanf(ptr @scan,ptr %pbase,ptr %pf,ptr %pm,ptr %pmf,ptr %pc,ptr %pcf,ptr %pcm,ptr %ptotal)
  %end = icmp eq i32 %n,-1
  br i1 %end,label %done,label %check
check:
  %ok = icmp eq i32 %n,8
  br i1 %ok,label %compute,label %fail
compute:
  %base = load double,ptr %pbase
  %valid0 = call i1 @llvm.is.fpclass.f64(double %base,i32 504)
  %bounded0 = fcmp ole double %base,1.0e+03
  %positive0 = fcmp oge double %base,0.0
  %within0 = and i1 %bounded0,%positive0
  %good0 = and i1 %within0,%valid0
  %accept0 = and i1 %good0,true
  %f = load double,ptr %pf
  %valid1 = call i1 @llvm.is.fpclass.f64(double %f,i32 504)
  %bounded1 = fcmp ole double %f,1.0e+03
  %positive1 = fcmp oge double %f,0.0
  %within1 = and i1 %bounded1,%positive1
  %good1 = and i1 %within1,%valid1
  %accept1 = and i1 %good1,%accept0
  %m = load double,ptr %pm
  %valid2 = call i1 @llvm.is.fpclass.f64(double %m,i32 504)
  %bounded2 = fcmp ole double %m,1.0e+03
  %positive2 = fcmp oge double %m,0.0
  %within2 = and i1 %bounded2,%positive2
  %good2 = and i1 %within2,%valid2
  %accept2 = and i1 %good2,%accept1
  %mf = load double,ptr %pmf
  %valid3 = call i1 @llvm.is.fpclass.f64(double %mf,i32 504)
  %bounded3 = fcmp ole double %mf,1.0e+03
  %positive3 = fcmp oge double %mf,0.0
  %within3 = and i1 %bounded3,%positive3
  %good3 = and i1 %within3,%valid3
  %accept3 = and i1 %good3,%accept2
  %c = load double,ptr %pc
  %valid4 = call i1 @llvm.is.fpclass.f64(double %c,i32 504)
  %bounded4 = fcmp ole double %c,1.0e+03
  %positive4 = fcmp oge double %c,0.0
  %within4 = and i1 %bounded4,%positive4
  %good4 = and i1 %within4,%valid4
  %accept4 = and i1 %good4,%accept3
  %cf = load double,ptr %pcf
  %valid5 = call i1 @llvm.is.fpclass.f64(double %cf,i32 504)
  %bounded5 = fcmp ole double %cf,1.0e+03
  %positive5 = fcmp oge double %cf,0.0
  %within5 = and i1 %bounded5,%positive5
  %good5 = and i1 %within5,%valid5
  %accept5 = and i1 %good5,%accept4
  %cm = load double,ptr %pcm
  %valid6 = call i1 @llvm.is.fpclass.f64(double %cm,i32 504)
  %bounded6 = fcmp ole double %cm,1.0e+03
  %positive6 = fcmp oge double %cm,0.0
  %within6 = and i1 %bounded6,%positive6
  %good6 = and i1 %within6,%valid6
  %accept6 = and i1 %good6,%accept5
  %total = load double,ptr %ptotal
  %valid7 = call i1 @llvm.is.fpclass.f64(double %total,i32 504)
  %bounded7 = fcmp ole double %total,1.0e+03
  %positive7 = fcmp oge double %total,0.0
  %within7 = and i1 %bounded7,%positive7
  %good7 = and i1 %within7,%valid7
  %accept7 = and i1 %good7,%accept6
  br i1 %accept7,label %main,label %fail
main:
  ; Subtract all strict subsets to isolate pair and triple effects.
  %dc = fsub double %c,%base
  %dm = fsub double %m,%base
  %df = fsub double %f,%base
  %bcm = fsub double %cm,%base
  %onecm = fsub double %bcm,%dc
  %dcm = fsub double %onecm,%dm
  %bcf = fsub double %cf,%base
  %onecf = fsub double %bcf,%dc
  %dcf = fsub double %onecf,%df
  %bmf = fsub double %mf,%base
  %onemf = fsub double %bmf,%dm
  %dmf = fsub double %onemf,%df
  %gain = fsub double %total,%base
  %cmadd = fadd double %dc,%dm
  %single = fadd double %cmadd,%df
  %fusion = fsub double %gain,%single
  %paired = fadd double %dcm,%dcf
  %pairs = fadd double %paired,%dmf
  %triple = fsub double %fusion,%pairs
  %third = fdiv double %triple,3.0
  %sumc = fadd double %dcm,%dcf
  %halfc = fmul double %sumc,0.5
  %creditc = fadd double %halfc,%third
  %sharec = fadd double %dc,%creditc
  %summ = fadd double %dcm,%dmf
  %halfm = fmul double %summ,0.5
  %creditm = fadd double %halfm,%third
  %sharem = fadd double %dm,%creditm
  %sumf = fadd double %dcf,%dmf
  %halff = fmul double %sumf,0.5
  %creditf = fadd double %halff,%third
  %sharef = fadd double %df,%creditf
  %sent = call i32 (ptr,...) @printf(ptr @out,double %dc,double %dm,double %df,double %dcm,double %dcf,double %dmf,double %triple,double %fusion,double %sharec,double %sharem,double %sharef)
  %success = icmp sgt i32 %sent,0
  br i1 %success,label %read,label %fail
done:
  ret i32 0
fail:
  ret i32 1
}
