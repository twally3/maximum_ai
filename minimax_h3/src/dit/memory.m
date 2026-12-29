// Read-only macOS counters for the opt-in transformer benchmark.
#include <mach/mach.h>
#include <sys/mount.h>
#include <sys/sysctl.h>
#include <stdbool.h>

struct h3_memory_stats {
    uint64_t disk, available, swap, pressure, footprint, peak, resident, compressed;
    uint64_t swapins, swapouts, compressor, wired, anonymous, system_swapins;
};

bool h3_memory_stats(struct h3_memory_stats *s) {
    struct statfs fs;
    struct xsw_usage swap;
    int pressure;
    size_t n = sizeof(pressure);
    if (statfs(".", &fs) ||
        sysctlbyname("kern.memorystatus_vm_pressure_level", &pressure, &n, NULL, 0)) return false;
    n = sizeof(swap);
    if (sysctlbyname("vm.swapusage", &swap, &n, NULL, 0)) return false;

    vm_statistics64_data_t vm;
    mach_msg_type_number_t count = HOST_VM_INFO64_COUNT;
    mach_port_t host = mach_host_self();
    kern_return_t status = host_statistics64(host, HOST_VM_INFO64, (host_info64_t)&vm, &count);
    mach_port_deallocate(mach_task_self(), host);
    if (status != KERN_SUCCESS) return false;
    task_vm_info_data_t task;
    count = TASK_VM_INFO_COUNT;
    if (task_info(mach_task_self(), TASK_VM_INFO, (task_info_t)&task, &count) != KERN_SUCCESS ||
        count < TASK_VM_INFO_REV6_COUNT || task.ledger_swapins < 0) return false;

    s->disk = (uint64_t)fs.f_bavail * fs.f_bsize;
    // Speculative pages are already included in free_count.
    s->available = ((uint64_t)vm.free_count + vm.external_page_count - vm.speculative_count) * vm_page_size;
    s->swap = swap.xsu_used;
    s->pressure = pressure;
    s->resident = task.resident_size;
    s->compressed = task.compressed;
    // The task ledger counts bytes read from swap. Host counters count pages.
    s->swapins = (uint64_t)task.ledger_swapins;
    s->system_swapins = vm.swapins * (uint64_t)vm_page_size;
    s->swapouts = vm.swapouts * (uint64_t)vm_page_size;
    s->compressor = vm.compressor_page_count * (uint64_t)vm_page_size;
    s->wired = vm.wire_count * (uint64_t)vm_page_size;
    s->anonymous = vm.internal_page_count * (uint64_t)vm_page_size;
    s->footprint = task.phys_footprint;
    s->peak = task.ledger_phys_footprint_peak;
    return true;
}

// Read counters only. The parent checks start time to reject recycled PIDs.
#include <libproc.h>
#include <sys/resource.h>

bool h3_app_memory(int pid, uint64_t *start, uint64_t *rss, uint64_t *footprint) {
    struct rusage_info_v0 info;
    if (proc_pid_rusage(pid, RUSAGE_INFO_V0, (rusage_info_t *)&info)) return false;
    *start = info.ri_proc_start_abstime;
    *rss = info.ri_resident_size;
    *footprint = info.ri_phys_footprint;
    return true;
}
