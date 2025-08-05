#!/usr/bin/env python3

import argparse
from m5.objects import RiscvO3CPU, Cache, TreePLRURP, PIFPrefetcher, L2XBar
import m5

from gem5.components.boards.simple_board import SimpleBoard
from gem5.components.cachehierarchies.classic.private_l1_private_l2_cache_hierarchy import (
    PrivateL1PrivateL2CacheHierarchy, )
from gem5.components.cachehierarchies.classic.no_cache import NoCache
from gem5.components.memory import SingleChannelDDR3_1600
from gem5.components.processors.base_cpu_core import BaseCPUCore
from gem5.components.processors.simple_processor import SimpleProcessor
from gem5.components.processors.cpu_types import CPUTypes
from gem5.components.processors.base_cpu_processor import BaseCPUProcessor
from gem5.simulate.exit_event import ExitEvent
from gem5.isas import ISA
from gem5.resources.resource import CustomResource, AbstractResource, BinaryResource
from gem5.simulate.simulator import Simulator
from gem5.utils.requires import requires


class ZeroLatencyCache(Cache):

    def __init__(self, size: str = "512KiB", assoc: int = 8):
        super(ZeroLatencyCache, self).__init__()
        self.size = size
        self.assoc = assoc
        self.tag_latency = 0
        self.data_latency = 0
        self.response_latency = 0
        self.mshrs = 16
        self.tgts_per_mshr = 20
        self.writeback_clean = False
        self.prefetcher = PIFPrefetcher()
        self.replacement_policy = TreePLRURP()


class ZeroLatencyL1DCache(ZeroLatencyCache):

    def __init__(self, size: str = "512KiB"):
        super(ZeroLatencyL1DCache, self).__init__(size=size, assoc=8)


class ZeroLatencyL1ICache(ZeroLatencyCache):

    def __init__(self, size: str = "64KiB"):
        super(ZeroLatencyL1ICache, self).__init__(size=size, assoc=8)


class ZeroLatencyL2Cache(ZeroLatencyCache):

    def __init__(self, size: str = "8MiB"):
        super(ZeroLatencyL2Cache, self).__init__(size=size, assoc=16)


class ZeroLatencyCacheHierarchy(PrivateL1PrivateL2CacheHierarchy):

    def __init__(self, l1d_size: str, l1i_size: str, l2_size: str):
        # Call parent constructor
        super().__init__(l1d_size, l1i_size, l2_size)

    def incorporate_cache(self, board) -> None:
        """Override to use zero-latency caches instead of standard caches"""

        # Set up the system port for functional access from the simulator.
        board.connect_system_port(self.membus.cpu_side_ports)

        for _, port in board.get_mem_ports():
            self.membus.mem_side_ports = port

        self.l2buses = [
            L2XBar() for i in range(board.get_processor().get_num_cores())
        ]

        for i, cpu in enumerate(board.get_processor().get_cores()):
            # Create zero-latency caches with the correct sizes
            l2_cache = ZeroLatencyL2Cache(size=self._l2_size)
            l2_node = self.add_root_child(f"l2-cache-{i}", l2_cache)

            l1i_cache = ZeroLatencyL1ICache(size=self._l1i_size)
            l1i_node = l2_node.add_child(f"l1i-cache-{i}", l1i_cache)

            l1d_cache = ZeroLatencyL1DCache(size=self._l1d_size)
            l1d_node = l2_node.add_child(f"l1d-cache-{i}", l1d_cache)

            self.l2buses[i].mem_side_ports = l2_node.cache.cpu_side
            self.membus.cpu_side_ports = l2_node.cache.mem_side

            l1i_node.cache.mem_side = self.l2buses[i].cpu_side_ports
            l1d_node.cache.mem_side = self.l2buses[i].cpu_side_ports

            cpu.connect_icache(l1i_node.cache.cpu_side)
            cpu.connect_dcache(l1d_node.cache.cpu_side)

            self._connect_table_walker(i, cpu)

            if board.get_processor().get_isa() == ISA.X86:
                int_req_port = self.membus.mem_side_ports
                int_resp_port = self.membus.cpu_side_ports
                cpu.connect_interrupt(int_req_port, int_resp_port)
            else:
                cpu.connect_interrupt()

        if board.has_coherent_io():
            self._setup_io_cache(board)


def get_caches(dcache_size: int,
               icache_size: int,
               l2_size: int,
               zero_latency: bool = False):
    if dcache_size == 0 and icache_size == 0:
        print("\033[91mWARNING: RUNNING WITH NOCACHE!\033[0m")
        return NoCache

    if zero_latency:
        print("\033[93mINFO: Using Zero-Latency Cache Hierarchy\033[0m")
        return ZeroLatencyCacheHierarchy(dcache_size, icache_size, l2_size)

    return PrivateL1PrivateL2CacheHierarchy(dcache_size, icache_size, l2_size)


def get_memory():
    return SingleChannelDDR3_1600()


def get_cpu(core_num: int = 1, verbose=True, debug=False, elen=32, vlen=1024):
    if debug:
        print("\033[91mWARNING: RUNNING IN ATOMIC MODE!\033[0m")
        # Create atomic cores with RVV support
        cores = [
            RISCVCore(enable_rvv=True,
                      elen=elen,
                      vlen=vlen,
                      cpu_id=0,
                      use_atomic=True)
        ]
        if verbose:
            cores[0].print_core_config()
        return BaseCPUProcessor(cores=cores)

    # Create O3 cores with RVV support
    cores = [
        RISCVCore(elen=elen, vlen=vlen, cpu_id=i, use_atomic=False)
        for i in range(core_num)
    ]
    if verbose:
        for core in cores:
            core.print_core_config()
        print()
    cpu = BaseCPUProcessor(cores=cores)

    return cpu


class RISCVCore(BaseCPUCore):
    """
    A RISC-V core with optional Vector Extension support.
    Can be configured for either O3 or Atomic CPU types.
    """

    def __init__(self,
                 enable_rvv=True,
                 elen=32,
                 vlen=1024,
                 cpu_id=0,
                 use_atomic=False):
        if use_atomic:
            from m5.objects import AtomicSimpleCPU

            core_obj = AtomicSimpleCPU(cpu_id=cpu_id)
        else:
            core_obj = RiscvO3CPU(cpu_id=cpu_id)

        super().__init__(core=core_obj, isa=ISA.RISCV)

        if enable_rvv:
            self.core.isa[0].elen = elen  # Element width
            self.core.isa[0].vlen = vlen  # Vector length
            cpu_type = "Atomic Core" if use_atomic else "Core"
            print(
                f"{cpu_type} {cpu_id}: RVV enabled (VLEN={vlen}, ELEN={elen})")
        else:
            cpu_type = "Atomic Core" if use_atomic else "Core"
            print(f"{cpu_type} {cpu_id}: Standard RISC-V (no RVV)")

    def print_core_config(self):
        """Print detailed configuration of this RISC-V core"""
        is_atomic = "AtomicSimpleCPU" in str(type(self.core))
        core_type = "Atomic" if is_atomic else "O3"

        print(f"=== {core_type} Core {self.core.cpu_id} Configuration ===")
        print(f"CPU Type: {type(self.core).__name__}")
        print(f"ISA: {self.get_isa()}")

        # Core parameters (only for O3 cores)
        if not is_atomic:
            print(f"Fetch Width: {self.core.fetchWidth}")
            print(f"Decode Width: {self.core.decodeWidth}")
            print(f"Rename Width: {self.core.renameWidth}")
            print(f"Issue Width: {self.core.issueWidth}")
            print(f"Write-back Width: {self.core.wbWidth}")
            print(f"Commit Width: {self.core.commitWidth}")

        # ISA-specific configuration
        isa_obj = self.core.isa[0]
        print(f"ISA Features:")

        # Check for vector extension attributes
        if hasattr(isa_obj, "vlen"):
            print(f"  Vector Extension: ENABLED")
            print(f"  VLEN: {isa_obj.vlen} bits")
            print(f"  ELEN: {isa_obj.elen} bits")
            print(f"  Max Vector Elements (32-bit): {isa_obj.vlen // 32}")
            print(f"  Max Vector Elements (64-bit): {isa_obj.vlen // 64}")
        else:
            print(f"  Vector Extension: DISABLED")

        # ROB and other microarchitectural parameters (only for O3 cores)
        if not is_atomic:
            print(f"Reorder Buffer Size: {self.core.numROBEntries}")
            print(f"Physical Registers (Int): {self.core.numPhysIntRegs}")
            print(f"Physical Registers (FP): {self.core.numPhysFloatRegs}")
            if hasattr(self.core, "numPhysVecRegs"):
                print(f"Physical Registers (Vec): {self.core.numPhysVecRegs}")

            # Cache and TLB info
            if hasattr(self.core, "icache"):
                print(f"I-Cache: {self.core.icache}")
            if hasattr(self.core, "dcache"):
                print(f"D-Cache: {self.core.dcache}")

        print("=" * 40)


def print_l1d_cache_config(hierarchy):
    """Print detailed L1D cache configuration"""
    print("=" * 50)
    print("CACHE HIERARCHY CONFIGURATION")
    print("=" * 50)

    # Check if it's a ZeroLatencyCacheHierarchy
    if isinstance(hierarchy, ZeroLatencyCacheHierarchy):
        print("Cache Type: Zero-Latency Cache Hierarchy")
        print("All cache latencies set to 0 (atomic-like timing)")
    else:
        print("Cache Type: Standard Private L1/L2 Cache Hierarchy")

    print("L1D Size:", hierarchy._l1d_size)
    print("L1D Associativity:", hierarchy._l1d_assoc)
    print("L1I Size:", hierarchy._l1i_size)
    print("L1I Associativity:", hierarchy._l1i_assoc)
    print("L2 Size:", hierarchy._l2_size)
    print("L2 Associativity:", hierarchy._l2_assoc)

    print("=" * 50)


def workbegin_handler():
    print("Region of interest begin")
    import m5

    global start_tick
    start_tick = m5.curTick()
    print(f"Start tick: {start_tick}")

    # Enable debug logging only during region of interest
    if hasattr(workbegin_handler, "debug_flags_to_enable"):
        import m5.debug

        for flag in workbegin_handler.debug_flags_to_enable:
            m5.debug.flags[flag].enable()
            print(f"Enabled debug flag for ROI: {flag}")
    if hasattr(workbegin_handler, "debug_output_file"):
        import m5.trace

        # Set debug output file - m5.trace.output expects a filename string
        m5.trace.output(args.debug_file)
        print(f"Debug output will be written to: {args.debug_file}")

    m5.stats.reset()
    yield False


def workend_handler():
    print("Region of interest end")
    import m5

    # Disable debug logging after region of interest
    if hasattr(workbegin_handler, "debug_flags_to_enable"):
        import m5.debug

        for flag in workbegin_handler.debug_flags_to_enable:
            m5.debug.flags[flag].disable()
            print(f"Disabled debug flag after ROI: {flag}")

    m5.stats.dump()
    yield True


requires(isa_required=ISA.RISCV)

# Parse command line arguments
parser = argparse.ArgumentParser(
    description=
    "Run RISC-V binary on gem5 with O3 CPU (following docs/Config.md)")
parser.add_argument("--debug",
                    action="store_true",
                    default=False,
                    help="Enable debug mode")
parser.add_argument(
    "--debug-flags",
    type=str,
    default="",
    help="Comma-separated list of debug flags (e.g., 'Exec,Decode')",
)
parser.add_argument(
    "--debug-file",
    type=str,
    default="",
    help="File to write debug output to (default: stdout)",
)
parser.add_argument("--binary",
                    type=str,
                    required=True,
                    help="Path to RISC-V binary to run")
parser.add_argument(
    "--binary-args",
    type=str,
    default="",
    help="Arguments to pass to the binary (space-separated)",
)

# RVV configuration
parser.add_argument("--vlen",
                    type=int,
                    default=1024,
                    help="Vector length in bits (default: 1024)")
parser.add_argument("--elen",
                    type=int,
                    default=32,
                    help="Element width in bits (default: 32)")

# CPU configuration
parser.add_argument("--cores",
                    type=int,
                    default=1,
                    help="Number of CPU cores (default: 1)")
parser.add_argument("--clk-freq",
                    type=str,
                    default="1GHz",
                    help="Clock frequency (default: 1GHz)")
parser.add_argument(
    "--verbose-config",
    action="store_true",
    help="Print detailed core configuration information",
)

# Cache configuration
parser.add_argument(
    "--l1i-size",
    type=str,
    default="64KiB",
    help="L1 instruction cache size (default: 64KiB)",
)
parser.add_argument(
    "--l1d-size",
    type=str,
    default="512KiB",
    help="L1 data cache size (default: 512KiB)",
)
parser.add_argument("--l2-size",
                    type=str,
                    default="8MiB",
                    help="L2 cache size (default: 8MiB)")
parser.add_argument(
    "--zero-latency",
    action="store_true",
    help=
    "Use zero-latency cache hierarchy (for atomic-like timing with O3 CPU modeling)",
)

args = parser.parse_args()

# Set up debug flags if specified
if args.debug_flags:
    import m5.debug

    flags = args.debug_flags.split(",")
    valid_flags = []
    for flag in flags:
        flag = flag.strip()
        try:
            # Check if flag exists
            debug_flag = m5.debug.flags[flag]
            valid_flags.append(flag)
            print(
                f"Debug flag '{flag}' will be enabled during region of interest"
            )
        except KeyError:
            print(f"Warning: Unknown debug flag '{flag}'")
            print(
                "Available debug flags include: Exec, Fetch, Decode, Rename, IEW, Commit"
            )

    if valid_flags:
        workbegin_handler.debug_flags_to_enable = valid_flags

    if args.debug_file:
        workbegin_handler.debug_output_file = args.debug_file

cache = get_caches(args.l1d_size,
                   args.l1i_size,
                   l2_size=args.l2_size,
                   zero_latency=args.zero_latency)
memory = get_memory()
cpu = get_cpu(args.cores, args.verbose_config, args.debug, args.elen,
              args.vlen)

# Create board
print("Setting up simulation board...")
board = SimpleBoard(
    clk_freq=args.clk_freq,
    processor=cpu,
    memory=memory,
    cache_hierarchy=cache,
)

print_l1d_cache_config(cache)

# Set up the binary workload
print(f"Loading binary: {args.binary}")
bin_args = args.binary_args.split()
if args.binary_args:
    print(f"Binary arguments: {' '.join(bin_args)}")
binary_resource = BinaryResource(args.binary)
board.set_se_binary_workload(binary_resource, arguments=bin_args)

# Create and run simulator
print("Creating simulator...")
simulator = Simulator(
    board=board,
    on_exit_event={
        ExitEvent.WORKBEGIN: workbegin_handler(),
        ExitEvent.WORKEND: workend_handler(),
    },
)

print("=" * 60)
print("Beginning RISC-V simulation!")
print("=" * 60)

simulator.run()
end_tick = m5.curTick()
print(f"End tick: {end_tick}")

print("=" * 60)
print("Simulation Complete")
print("=" * 60)
print("Exiting @ tick {} because {}.".format(
    simulator.get_current_tick(),
    simulator.get_last_exit_event_cause(),
))
