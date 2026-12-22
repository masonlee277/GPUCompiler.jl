# turning off optional optimizations, by the identifiers in a comma-separated list
#
# The list is part of the compiler target, and thus of every cache key, so that code compiled
# with other settings is never reused. It is read from the environment when a target is
# created, and can be overridden with the `disable` keyword of the target. (Set it before Julia
# starts: launching a kernel again doesn't create a new target.)

listed_names(variable) = filter(!isempty, strip.(split(get(ENV, variable, ""), ',')))

default_disabled() = join(listed_names("AEOLUS_INFRA_DISABLE"), ',')

is_enabled(id::String, disabled::String=default_disabled()) =
    !any(name -> strip(name) == id, eachsplit(disabled, ','))

# (targets without a `disable` field have nothing to leave out)
is_enabled(target::AbstractCompilerTarget, id::String) =
    !hasproperty(target, :disable) || is_enabled(id, target.disable)
