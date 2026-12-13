// newlib heap for the Vita (replaces libc's sbrk.o) + the dynarec's code block.
// The code block is reserved FIRST, before the heap, so it lands next to the executable: the dynarec's ARM branches
// (bl, +-32 MB) reach the core's functions directly. After a 200 MB heap they were ~220 MB away ("genjmp: out of range").
#include <errno.h>
#include <reent.h>
#include <psp2/kernel/sysmem.h>
#include <psp2/kernel/threadmgr.h>

int _newlib_heap_size_user = 128 * 1024 * 1024;
extern int _newlib_vm_size_user; // sizeof(*ndrc), exported by the core

static SceUID s_heap_block = -1, s_vm_block = -1;
static char *s_base, *s_cur, *s_end;
static SceKernelLwMutexWork s_mutex;

int getVMBlock(void) { return s_vm_block; }

void _init_vita_heap(void)
{
	sceKernelCreateLwMutex(&s_mutex, "sbrk", 0, 0, 0);
	s_vm_block = sceKernelAllocMemBlockForVM("code", (_newlib_vm_size_user + 0xFFFFF) & ~0xFFFFF);
	unsigned size = _newlib_heap_size_user;
	s_heap_block = sceKernelAllocMemBlock("heap", SCE_KERNEL_MEMBLOCK_TYPE_USER_RW, size, 0);
	if (s_heap_block < 0) { s_base = s_cur = s_end = 0; return; }
	void *b;
	sceKernelGetMemBlockBase(s_heap_block, &b);
	s_base = s_cur = (char *)b;
	s_end = s_base + size;
}

void _free_vita_heap(void)
{
	sceKernelDeleteLwMutex(&s_mutex);
	if (s_heap_block >= 0) sceKernelFreeMemBlock(s_heap_block);
	s_heap_block = -1;
}

int _get_vita_heap_size(void) { return s_end - s_base; }

void *_sbrk_r(struct _reent *r, ptrdiff_t incr)
{
	sceKernelLockLwMutex(&s_mutex, 1, 0);
	char *prev = s_cur;
	if (!s_base || s_cur + incr > s_end || s_cur + incr < s_base) {
		sceKernelUnlockLwMutex(&s_mutex, 1);
		r->_errno = ENOMEM;
		return (void *)-1;
	}
	s_cur += incr;
	sceKernelUnlockLwMutex(&s_mutex, 1);
	return prev;
}
