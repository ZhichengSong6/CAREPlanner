"""Read-only CF adapter: retain the complete causally issued history.

The legacy reader discarded commands before the measured-state stamp. That is
enough to integrate state age, but not to select e_M for commands still pending
in the preceding21ms. Native TB2 alone selects its pending window; this adapter
does not guess a clock offset or invent any future command.
"""
import numpy as np

def install(reader):
    original=reader.ordered_history
    def complete(times,velocities,state_stamp):
        times=np.asarray(times,np.int64)
        if not len(times):return original(times,velocities,state_stamp)
        # Keep original's ordering/dedup/state-coverage validation, while
        # retaining every actually supplied causal publication before the
        # model chooses its own pending21ms envelope.
        return original(times,velocities,min(int(state_stamp),int(times[0])))
    reader.ordered_history=complete
    return complete
