.PHONY: help deploy build up down restart logs logs-bot logs-db status migrate test check-recognition check-text check-voice check-vision clean

# Default target
.DEFAULT_GOAL := help

help:
	@echo "======================================================================"
	@echo " FamilyTasksBot Management"
	@echo "======================================================================"
	@echo "  make deploy            - Собрать/обновить образы, создать сеть и перезапустить"
	@echo "  make build             - Собрать Docker образ бота"
	@echo "  make up                - Запустить контейнеры в фоновом режиме"
	@echo "  make down              - Остановить все контейнеры"
	@echo "  make restart           - Перезапустить контейнеры"
	@echo "  make logs              - Просмотр логов всех сервисов (следить в реальном времени)"
	@echo "  make logs-bot          - Просмотр логов только Telegram бота"
	@echo "  make logs-db           - Просмотр логов PostgreSQL"
	@echo "  make status            - Проверить статус контейнеров"
	@echo "  make migrate           - Выполнить миграцию данных из tasks.db в PostgreSQL"
	@echo "  make test              - Запустить тесты pytest"
	@echo "  make check-recognition - Проверить распознавание текста, голоса и картинок"
	@echo "  make check-text        - Проверить только распознавание текста (Ollama LLM)"
	@echo "  make check-voice       - Проверить только распознавание голоса (Whisper ASR)"
	@echo "  make check-vision      - Проверить только распознавание картинок (Ollama Vision)"
	@echo "======================================================================"

deploy:
	@echo "🚀 [Deploy] Начало развертывания FamilyTasksBot..."
	@echo "1. Остановка локального процесса бота на хосте (если запущен)..."
	@pkill -f "python.*bot.py" 2>/dev/null || true
	@echo "2. Проверка наличия общей docker сети 'shared_network'..."
	@docker network create shared_network 2>/dev/null || true
	@echo "3. Сборка образов и запуск контейнеров (PostgreSQL + Bot)..."
	docker compose up -d --build --remove-orphans
	@echo "4. Проверка состояния сервисов..."
	@sleep 2
	docker compose ps
	@echo "✅ [Deploy] Развертывание успешно завершено!"
	@echo "Для просмотра логов выполните: make logs"

build:
	docker compose build

up:
	@docker network create shared_network 2>/dev/null || true
	docker compose up -d

down:
	docker compose down

restart:
	docker compose restart

logs:
	docker compose logs -f --tail=100

logs-bot:
	docker compose logs -f --tail=100 bot

logs-db:
	docker compose logs -f --tail=100 postgres

status:
	docker compose ps

migrate:
	docker compose exec bot python -m database migrate

test:
	.venv/bin/pytest tests/

define run_check_recognition
	@set -- $(1); \
	if [ -n "$(ONLY)" ]; then set -- "$$@" --only "$(ONLY)"; fi; \
	if [ -n "$(TEXT)" ]; then set -- "$$@" --text "$(TEXT)"; fi; \
	if [ -n "$(VERBOSE)" ]; then set -- "$$@" --verbose; fi; \
	if [ "$(LOCAL)" != "1" ] && docker compose ps -q --status running bot 2>/dev/null | grep -q .; then \
		echo "🐳 Контейнер 'bot' запущен — выполняю проверку внутри Docker..."; \
		if [ -n "$(IMAGE)" ]; then \
			docker compose cp "$(IMAGE)" bot:/tmp/_check_vision_input && \
			set -- "$$@" --image /tmp/_check_vision_input; \
		fi; \
		if [ -n "$(AUDIO)" ]; then \
			docker compose cp "$(AUDIO)" bot:/tmp/_check_voice_input && \
			set -- "$$@" --audio /tmp/_check_voice_input; \
		fi; \
		docker compose exec -T bot python - "$$@" < scripts/check_recognition.py; \
		rc=$$?; \
		if [ -n "$(IMAGE)" ]; then docker compose exec -T bot rm -f /tmp/_check_vision_input 2>/dev/null || true; fi; \
		if [ -n "$(AUDIO)" ]; then docker compose exec -T bot rm -f /tmp/_check_voice_input 2>/dev/null || true; fi; \
		exit $$rc; \
	else \
		if [ -n "$(IMAGE)" ]; then set -- "$$@" --image "$(IMAGE)"; fi; \
		if [ -n "$(AUDIO)" ]; then set -- "$$@" --audio "$(AUDIO)"; fi; \
		PY=".venv/bin/python"; [ -x "$$PY" ] || PY="python3"; \
		echo "💻 Контейнер 'bot' не запущен — выполняю проверку локально ($$PY)..."; \
		"$$PY" scripts/check_recognition.py "$$@"; \
	fi
endef

check-recognition:
	$(call run_check_recognition,)

check-text:
	$(call run_check_recognition,--only text)

check-voice:
	$(call run_check_recognition,--only voice)

check-vision:
	$(call run_check_recognition,--only vision)

clean:
	docker compose down -v --remove-orphans
