##@ Monitoring & Debugging

.PHONY: health list-models logs logs-vllm shell-vllm status update-models

status: ## Show status of the inference service
	@echo "$(CYAN)Service Status:$(RESET)"
	docker compose -f $(INFER_COMPOSE) ps
	@echo ""
	@echo "$(CYAN)Health Check Summary:$(RESET)"
	@docker compose -f $(INFER_COMPOSE) exec -T vllm-gpu curl -s http://localhost:8003/health 2>/dev/null && echo "$(GREEN)[OK] vllm-gpu (8003)$(RESET)" || echo "$(RED)[DOWN] vllm-gpu (8003)$(RESET)"

logs: ## Show logs from the inference service
	docker compose -f $(INFER_COMPOSE) logs -f

logs-vllm: ## Show logs from vLLM service specifically
	docker compose -f $(INFER_COMPOSE) logs -f vllm-gpu

health: ## Perform detailed health check on the inference service
	@echo "$(CYAN)Performing detailed health checks...$(RESET)"
	@curl -s http://localhost:8003/health | jq . 2>/dev/null || echo "$(RED)vLLM (8003): Not responding$(RESET)"

##@ Development & Shell Access

shell-vllm: ## Shell access to vLLM container
	docker compose -f $(INFER_COMPOSE) exec vllm-gpu /bin/bash

##@ Model Management

update-models: ## Update model cache and permissions
	@echo "$(CYAN)Updating model cache...$(RESET)"
	@if [ -d "/mnt/ai-data/models" ]; then \
		sudo chown -R $(USER):$(USER) /mnt/ai-data/models/; \
		echo "$(GREEN)Model directory permissions updated.$(RESET)"; \
	else \
		echo "$(YELLOW)Model directory /mnt/ai-data/models not found.$(RESET)"; \
	fi

list-models: ## List available models in /mnt/ai-data/models
	@echo "$(CYAN)Available models:$(RESET)"
	@if [ -d "/mnt/ai-data/models" ]; then \
		ls -la /mnt/ai-data/models/; \
	else \
		echo "$(RED)Model directory /mnt/ai-data/models not found.$(RESET)"; \
	fi

