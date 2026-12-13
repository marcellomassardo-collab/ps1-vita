// vita-elf-create appends the module tables after the code segment; when the code ends exactly on a 64 KB page, the
// linker puts the data right after it and the tool crashes (heap corruption, no message). build.sh then rebuilds with
// a bigger PS1V_PAD, which moves the end of the code off the page boundary
#ifndef PS1V_PAD
#define PS1V_PAD 16
#endif
__attribute__((used)) const char ps1v_pad[PS1V_PAD] = { 1 };
