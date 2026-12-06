##@ Help

.PHONY: help

help: ## Display this help message
	@echo "$(CYAN)AI experiments laboratory$(RESET)"
	@echo "$(CYAN)Model internals lab on the RTX 5090 + 16-core Ryzen 9950X workstation$(RESET)"
	@echo ""
	@awk 'BEGIN {FS = ":.*##"; printf "Usage:\n  make $(CYAN)<target>$(RESET)\n"} /^[a-zA-Z_0-9-]+:.*?##/ { printf "  $(CYAN)%-20s$(RESET) %s\n", $$1, $$2 } /^##@/ { printf "\n$(YELLOW)%s$(RESET)\n", substr($$0, 5) } ' $(MAKEFILE_LIST)
	@echo ""
	@echo "$(YELLOW)Service Endpoints:$(RESET)"
	@echo "  $(GREEN)vLLM Service:$(RESET)    http://localhost:8003/v1"
	@echo ""
	@echo "$(YELLOW)Model Directory:$(RESET)  /mnt/ai-data/models/"
