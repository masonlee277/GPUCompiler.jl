# turning off optional optimizations, by the identifiers in a comma-separated list
#
# The list is part of the compiler target, and thus of every cache key, so that code compiled
# with other settings is never reused. It is read from the environment when a target is
# created, and can be overridden with the `disable` keyword of the target. (Set it before Julia
# starts: launching a kernel again doesn't create a new target.)

# These are only on if AEOLUS_INFRA_ENABLE lists them. Short powers (F28) and math functions that
# are more accurate than those of the device library (F76) change the bits of results. The others
# aren't known to keep them: device functions without branches (F18), pairs of Float32 operations
# (F19), shared reciprocals of exact divisions (F37), scaling of divisions, guards for NaN and
# min/max (F54), and powers of ordinary numbers (F72)
const OFF_BY_DEFAULT = ("F18", "F19", "F28", "F37", "F54", "F72", "F76")

function default_disabled()
    ids(name) = filter(!isempty, strip.(split(get(ENV, name, ""), ',')))
    return join([ids("AEOLUS_INFRA_DISABLE"); setdiff(OFF_BY_DEFAULT, ids("AEOLUS_INFRA_ENABLE"))], ',')
end

is_enabled(id::String, disabled::String=default_disabled()) =
    !any(name -> strip(name) == id, eachsplit(disabled, ','))

# (targets without a `disable` field have nothing to leave out)
is_enabled(target::AbstractCompilerTarget, id::String) =
    !hasproperty(target, :disable) || is_enabled(id, target.disable)
