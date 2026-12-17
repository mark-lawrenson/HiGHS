#ifndef HIGHS_RUST_COMPAT_CONFIG_H
#define HIGHS_RUST_COMPAT_CONFIG_H

/* The default library uses 32-bit HighsInt. A library built with
   `--features highsint64` comes with its own HConfig.h that defines
   HIGHSINT64; put its directory before this one on the include path. */
#ifdef HIGHSINT64
#error "This HConfig.h is for the 32-bit HighsInt library; use the HConfig.h of the highsint64 build"
#endif

#endif
