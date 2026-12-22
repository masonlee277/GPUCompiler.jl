# turning off optional optimizations, by the identifiers in a comma-separated list
#
# The list is part of the compiler target, and thus of every cache key, so that code compiled
# with other settings is never reused. It is read from the environment when a target is
# created, and can be overridden with the `disable` keyword of the target. (Set it before Julia
# starts: launching a kernel again doesn't create a new target.)

# These are only on if AEOLUS_INFRA_ENABLE lists them: pairs of Float32 operations (F19P), which
# aren't known to keep the bits of every result yet
const OFF_BY_DEFAULT = ("F19P",)

function default_disabled()
    ids(name) = filter(!isempty, strip.(split(get(ENV, name, ""), ',')))
    return join([ids("AEOLUS_INFRA_DISABLE"); setdiff(OFF_BY_DEFAULT, ids("AEOLUS_INFRA_ENABLE"))], ',')
end

# (targets without a `disable` field have nothing to leave out)
is_enabled(target::AbstractCompilerTarget, id::String) =
    !hasproperty(target, :disable) ||
    !any(name -> strip(name) == id, eachsplit(target.disable, ','))
