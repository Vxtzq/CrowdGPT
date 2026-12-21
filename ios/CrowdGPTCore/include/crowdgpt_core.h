/* crowdgpt_core: the crowdgpt-burn client as a static library (see src/ffi.rs). */
#ifndef CROWDGPT_CORE_H
#define CROWDGPT_CORE_H

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/* One event of the run as a NUL-terminated JSON object, valid only during the call.
 * "type" is one of:
 *   status    {"status": "idle"|"waiting"|"downloading"|"preparing"|"training"|"uploading"}
 *   paused    {"paused": bool}
 *   progress  {"done": bytes, "total": bytes}
 *   step      {"step", "steps", "loss", "tokensPerSec", "minutesLeft", "round"}
 *   submitted {"counted": bool}
 *   log       {"level": "INFO"|"WARNING"|"ERROR"|..., "message": string}
 * Called from the run's threads, never the main thread. */
typedef void (*cg_callback)(void *context, const char *event_json);

/* Trains in the coordinator's rounds with `crowdgpt-burn run`'s options (no program
 * name), e.g. {"--token", T, "--device", "metal", "--no-tui"}, until cg_stop, --rounds
 * or the coordinator's refusal. Blocks: call it on a thread of its own.
 * Returns 0 done, 1 failed, 2 no session, 3 no device, 6 a task this client can't
 * train, 7 refused by the coordinator, 64 bad options, 101 the client panicked. */
int32_t cg_run(const char *const *argv, size_t argc, cg_callback callback, void *context);

/* Training ends at the next safe step, an upload under way gets 15 s more, and cg_run
 * returns. Does nothing when no run is going. */
void cg_stop(void);

/* Pauses training at the next safe step, or starts it again. */
void cg_set_paused(bool paused);

/* Signs in; server may be NULL for CrowdGPT's own. On success sets *token, else *error.
 * Free either with cg_string_free. Blocks on the network. */
bool cg_login(const char *server, const char *user, const char *password,
              char **token, char **error);

/* The default coordinator URL. Free with cg_string_free. */
char *cg_default_server(void);

void cg_string_free(char *text);

#ifdef __cplusplus
}
#endif

#endif
