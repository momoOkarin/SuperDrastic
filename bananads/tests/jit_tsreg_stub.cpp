// The AArch64 JIT's TSREG dispatch (jit.tsreg: ARM_DispatchTs, defined in ARMJIT_A64/ARMJIT_Linkage.S) has no
// definition on other hosts (the x64 linkage has plain ARM_Dispatch only); melonDS's loops reference it from
// code that never runs there (ExtTsReg is the AArch64 compiler's OptTsReg option, false here), but whether the
// LTO link prunes that branch or keeps it decides whether the symbol is needed: kept, the link wants it
// defined. This translation unit is added to the core-linking executables so the x64 links do not depend on
// LTO's mood. Never called on a non-AArch64 host: the CPU never enters a JIT block through it
#if !defined(__aarch64__)
extern "C" void ARM_DispatchTs(void*, void*, void*, void*) {}
#endif
