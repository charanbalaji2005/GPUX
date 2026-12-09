# Security policy

GPUX runs unprivileged and never modifies GPU clocks, power limits, fan curves, firmware or driver settings. It reads NVML telemetry only. It writes only to its data directory (`gpux config`) and to paths you pass explicitly (`--out`, `--log`). `gpux memory --file` only reads the given file.

Please report vulnerabilities privately to the maintainers (add a contact address here before publishing) rather than in public issues.
