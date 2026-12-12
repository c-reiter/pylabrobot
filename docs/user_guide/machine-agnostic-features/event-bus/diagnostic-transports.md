# Diagnostic transport events

The EventBus can also report transport and controller diagnostics. These records are distinct from
semantic frontend-operation events, but they inherit enclosing operation context when available.

| Component | Events | Fields |
| --- | --- | --- |
| `io.Serial`, `io.USB`, `io.FTDI`, `io.HID`, `io.Socket` | `io.dispatch`, `io.write`, `io.read` | transport, operation, device, device ID, frame bytes and time |
| Serial, USB, FTDI and HID controls | `io.operation` | operation, device ID, setting and time |
| `io.HTTP` | `io.dispatch`, `io.response_headers` | method, time and response status |
| `CommandLineTransport` | `io.dispatch`, `io.returned` | operation, time and exit code |
| Hamilton text protocol | `hamilton.request`, `hamilton.reply` | command ID, module, command and optional reply time and clock |
| Hamilton USB driver | `firmware.command.started`, `.completed`, `.failed` | issuing module, command, response or error details |
| Brooks PreciseFlex | `precise_flex.firmware_command.started`, `.completed`, `.failed` | controller `device`, command, response or error details |

Use diagnostic records when controller-level or transport-level detail is needed. Semantic events
remain the authoritative description of a public PLR operation.

## Reading the events

An `io.dispatch` records a write attempt before submission. An `io.write` records completion at
the transport boundary. A failed attempt may have no completion, and even a successful socket
drain does not confirm the device acted. An `io.read` describes a nonempty read. Recover the
original frame with `bytes.fromhex(event.data["payload_hex"])`. The `data` field is for display.
HID frames include the report ID. Treat frame data and device IDs as sensitive.

The transport samples `observed_at_us` in Unix microseconds at the I/O boundary, on the worker
when one performs the transfer. The event timestamp describes publication, which may be later.
USB reads use the last successful transfer in the frame. A cancelled caller may still receive
an event for a USB read that had already started. Buffered FTDI reads retain the original time.

HTTP and command-line events expose only `transport`, `operation`, `observed_at_us` and, when
available, `status` or `returncode`. They omit URLs, headers, bodies, executable names, arguments
and process output. This restriction concerns the event data. Review any context you attach,
logs and separate capture files before sharing them.

A Hamilton request begins a new exchange. The router publishes `hamilton.reply` in the
requesting task when it matches a reply, including a firmware error. It passes along the
frame's `observed_at_us` and optional `clock` label. A missing label with a timestamp denotes
the local host. A missing timestamp means the acquisition time is unknown. Unmatched frames,
timeouts and failures of the link do not yield a reply event.
