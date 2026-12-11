"""The memory one grade reserves on its host (grade.py admits grades by it; the Modal workers size their inputs by it)."""

# A grade's peak memory over all its processes (the chip's phase and corner pools copy the program's state), measured on
# every family's starting kernel and the heaviest shapes (4-133 GB): never above this line in the starting kernel's chip
# time.
GRADE_MEM_BASE_GB = 30.0
GRADE_MEM_GB_PER_MS = 25.0


def grade_mem_gb(task: dict) -> float:
    return GRADE_MEM_BASE_GB + GRADE_MEM_GB_PER_MS * float(task["template_ns"]) / 1e6
