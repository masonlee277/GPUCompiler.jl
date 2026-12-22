# turning off optional optimizations, by the identifiers in a comma-separated list
#
# The list is part of the compiler target, and thus of every cache key, so that code compiled
# with other settings is never reused. It is read from the environment when a target is
# created, and can be overridden with the `disable` keyword of the target. (Set it before Julia
# starts: launching a kernel again doesn't create a new target.)

default_disabled() = get(ENV, "AEOLUS_INFRA_DISABLE", "")

# (targets without a `disable` field have nothing to leave out)
is_enabled(target::AbstractCompilerTarget, id::String) =
    !hasproperty(target, :disable) ||
    !any(name -> strip(name) == id, eachsplit(target.disable, ','))
