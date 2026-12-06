##@ Verification (long-running runbook entries as logged scripts; workstation only)

.PHONY: verify

# A runbook entry whose stages run for hours is driven by a committed script
# under scripts/verification/, one per entry, rather than pasted stage by
# stage. The target tees the whole run to a log file, because the runbook
# records the decisive lines of the operator's reported output and the log
# is the whole of it. The script calls the tier's make targets, which resolve the venv
# interpreter through RUN_PY (KB-95), so it never spells python itself.
# The pipe into tee runs inside an explicit bash with pipefail, because make
# runs recipes under /bin/sh, which is dash on the workstation and has no
# pipefail: the script's exit would otherwise be tee's (KB-97).
# DETACH=1 starts the script in its own session under nohup, writing the
# log directly and appending exit=<rc> when it ends, so a run of hours
# survives the operator's terminal closing; the log is the same report.
# make hands its command-line variable definitions to every sub-make, both
# through MAKEFLAGS and as exported environment variables, and the script's
# stages are sub-makes, so ARGS (this target's, not theirs) is dropped on
# both channels before the script runs: FT.organisms's third attempt saw
# organism-generate append it to its own arguments, and train-sft would
# have refused it as an override (KB-98).
VERIFY_SCRIPTS := scripts/verification
VERIFY_LOG_DIR ?= /mnt/ai-data/logs/verification

verify: ## Run one long-running runbook entry as a logged, resumable script: make verify ENTRY=ft-organisms ARGS="--recipe ... --teacher ..." [DETACH=1]
ifdef AI_SANDBOX
	@printf '[ERROR] verify: this target requires the workstation\n'; \
	printf '  Found: AI_SANDBOX is set, so there is no GPU, no /mnt/ai-data, and no running services.\n'; \
	printf '  Solution: run it on the workstation and paste the log into the entry\n'; \
	printf '  Command: make verify ENTRY=%s\n' "$(ENTRY)"; \
	exit 1
else
	@test -n "$(ENTRY)" || { printf '[ERROR] verify: ENTRY is required\n'; \
	  printf '  Available: %s\n' "$$(ls $(VERIFY_SCRIPTS)/*.sh | xargs -n1 basename | sed 's/\.sh$$//' | tr '\n' ' ')"; \
	  printf '  Command: make verify ENTRY=ft-organisms ARGS="--recipe ... --teacher ..."\n'; exit 2; }
	@test -f "$(VERIFY_SCRIPTS)/$(ENTRY).sh" || { printf '[ERROR] verify: no script for %s\n' "$(ENTRY)"; \
	  printf '  Found: %s\n' "$$(ls $(VERIFY_SCRIPTS)/*.sh | xargs -n1 basename | sed 's/\.sh$$//' | tr '\n' ' ')"; \
	  printf '  Solution: name a script under %s without its .sh\n' "$(VERIFY_SCRIPTS)"; exit 2; }
	@printf '[INFO] GPU work stays serialized: one GPU consumer at a time (see AGENTS.md)\n'
	@mkdir -p "$(VERIFY_LOG_DIR)"
	@log="$(VERIFY_LOG_DIR)/$(ENTRY)_$$(date -u +%Y%m%d_%H%M%S).log"; \
	printf '[INFO] Log: %s\n' "$$log"; \
	if [ -n "$(DETACH)" ]; then \
	  RUN_PY="$(RUN_PY)" NO_COLOR=1 setsid nohup bash -c \
	    'unset MAKEFLAGS MFLAGS ARGS; script=$$1; log=$$2; shift 2; bash "$$script" "$$@"; printf "exit=%s\n" "$$?" >> "$$log"' \
	    verify "$(VERIFY_SCRIPTS)/$(ENTRY).sh" "$$log" $(ARGS) >"$$log" 2>&1 </dev/null & \
	  printf '[INFO] Detached: pid %s; the run survives this terminal closing\n' "$$!"; \
	  printf '  Follow: tail -f %s\n' "$$log"; \
	  printf '  Done when the last line reads exit=<rc>\n'; \
	else \
	  RUN_PY="$(RUN_PY)" NO_COLOR=1 bash -o pipefail -c \
	    'unset MAKEFLAGS MFLAGS ARGS; script=$$1; log=$$2; shift 2; bash "$$script" "$$@" 2>&1 | tee "$$log"' \
	    verify "$(VERIFY_SCRIPTS)/$(ENTRY).sh" "$$log" $(ARGS); \
	  rc=$$?; \
	  printf '[INFO] Log: %s\n' "$$log"; \
	  printf 'exit=%s\n' "$$rc"; \
	  exit $$rc; \
	fi
endif
