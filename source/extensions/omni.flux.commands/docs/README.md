# Overview

Collection of undoable commands that can be invoked with the `omni.kit.commands` API.

`SetFluxLayerMutenessCommand` mutes or unmutes a sublayer in the stage and in the muteness the root layer saves. Kit's
`SetLayerMuteness` changes only the stage for a layer that the root layer saved as muted, so that layer would open
muted again. The command writes the saved muteness whatever the muteness scope of the layers state is. It accepts any
spelling of the layer's path, resolves it to the layer's own identifier, and does nothing for a layer it cannot find.
