import asyncio
from datetime import datetime, timedelta
import logging
import re
from typing import Any, Dict, Optional
import uuid

import caldav
import icalendar

from calendar_sync.config import (
    CALDAV_CALENDAR_NAME,
    CALDAV_ENABLED,
    CALDAV_PASSWORD,
    CALDAV_URL,
    CALDAV_USERNAME,
)
from tz_utils import BOT_TIMEZONE, ensure_tz

logger = logging.getLogger("FamilyTasksBot.CalendarSync")


class CalendarSyncService:
    """
    Сервис синхронизации событий с Apple Calendar / CalDAV.
    Позволяет создавать события календаря с указанием даты, времени,
    места проведения, ссылки на видеовстречу и контактных данных.
    """

    def __init__(
        self,
        url: str = CALDAV_URL,
        username: str = CALDAV_USERNAME,
        password: str = CALDAV_PASSWORD,
        calendar_name: str = CALDAV_CALENDAR_NAME,
        enabled: bool = CALDAV_ENABLED,
    ):
        self.url = url.strip()
        self.username = username.strip()
        self.password = password.strip()
        self.calendar_name = calendar_name.strip()
        self.enabled = enabled
        self.active_calendar_name: Optional[str] = None

    @property
    def is_enabled(self) -> bool:
        """Интеграция активна только если включена и заданы учетные данные CalDAV."""
        return bool(self.enabled and self.url and self.username and self.password)

    def _get_dav_client(self) -> caldav.DAVClient:
        """
        Создает и настраивает экземпляр caldav.DAVClient.
        Принудительно отключает HTTP/2 и HTTP/3 в niquests сессии,
        так как сервера Apple iCloud CalDAV сбрасывают HTTP/2 потоки (Stream reset 0x101)
        при выполнении WebDAV команд PROPFIND/REPORT.
        """
        client = caldav.DAVClient(
            url=self.url,
            username=self.username,
            password=self.password,
        )
        try:
            import niquests
            client.session = niquests.Session(disable_http2=True, disable_http3=True)
        except Exception as e:
            logger.debug("Не удалось настроить niquests сессию с принудительным HTTP/1.1: %s", e)
        return client

    @staticmethod
    def _get_calendar_name(cal: Any) -> str:
        """Возвращает отображаемое имя календаря без устаревших предупреждений."""
        if hasattr(cal, "get_display_name"):
            try:
                name = cal.get_display_name()
                if isinstance(name, str) and name:
                    return name
            except Exception:
                pass
        raw = getattr(cal, "name", "")
        if isinstance(raw, str) and raw:
            return raw
        disp = getattr(cal, "display_name", "")
        if isinstance(disp, str) and disp:
            return disp
        return ""

    def _sync_check_connection(self) -> str:
        """
        Синхронно проверяет доступность CalDAV сервера, корректность учетных данных
        и наличие целевого календаря.
        Если доступ есть — возвращает название активного календаря.
        Если доступа нет — выбрасывает RuntimeError с подробным описанием причины.
        """
        if not self.enabled:
            return ""

        if not self.url or not self.username or not self.password:
            missing = []
            if not self.url:
                missing.append("CALDAV_URL")
            if not self.username:
                missing.append("CALDAV_USERNAME")
            if not self.password:
                missing.append("CALDAV_PASSWORD")
            err_msg = (
                f"CalDAV включен в конфигурации (CALDAV_ENABLED=true), но не заданы "
                f"обязательные параметры: {', '.join(missing)}!"
            )
            logger.critical("❌ %s", err_msg)
            raise RuntimeError(err_msg)

        try:
            client = self._get_dav_client()
            principal = client.principal()
            calendars = principal.calendars()
        except Exception as e:
            err_msg = (
                f"Не удалось подключиться к CalDAV серверу '{self.url}' "
                f"под пользователем '{self.username}': {e}"
            )
            logger.critical("❌ %s", err_msg)
            raise RuntimeError(err_msg) from e

        if not calendars:
            err_msg = (
                f"Подключение к CalDAV '{self.url}' успешно, но для учетной записи "
                f"'{self.username}' не найдено ни одного доступного календаря!"
            )
            logger.critical("❌ %s", err_msg)
            raise RuntimeError(err_msg)

        target_cal = None
        cal_names = []
        for c in calendars:
            c_name = self._get_calendar_name(c)
            cal_names.append(c_name)
            if self.calendar_name and c_name.strip().lower() == self.calendar_name.lower():
                target_cal = c
                break

        if self.calendar_name:
            if not target_cal:
                err_msg = (
                    f"Указанный календарь '{self.calendar_name}' не найден на сервере CalDAV. "
                    f"Доступные календари: {cal_names}"
                )
                logger.critical("❌ %s", err_msg)
                raise RuntimeError(err_msg)
            selected_name = self._get_calendar_name(target_cal) or self.calendar_name
        else:
            target_cal = calendars[0]
            selected_name = self._get_calendar_name(target_cal) or "Default"

        self.active_calendar_name = selected_name
        logger.info(
            "✅ Связь с Apple Calendar (CalDAV) успешно установлена (сервер: %s, пользователь: %s, календарь: '%s').",
            self.url,
            self.username,
            selected_name,
        )
        return selected_name

    async def check_connection(self) -> str:
        """
        Асинхронно проверяет доступность CalDAV сервера в отдельном потоке.
        Выбрасывает RuntimeError при ошибке доступа.
        """
        return await asyncio.to_thread(self._sync_check_connection)

    @staticmethod
    def _build_event_description(
        description: Optional[str] = None,
        contact_info: Optional[str] = None,
        meeting_url: Optional[str] = None,
    ) -> str:
        """Формирует текстовое описание события для поля DESCRIPTION в iCalendar."""
        desc_parts = []
        if description:
            clean_desc = re.sub(r"</?b>", "", description).strip()
            if clean_desc:
                desc_parts.append(clean_desc)
        if contact_info:
            desc_parts.append(f"📞 Контакт: {contact_info}")
        if meeting_url:
            desc_parts.append(f"🔗 Ссылка для созвона: {meeting_url}")
        return "\n".join(desc_parts)

    def _build_ical_event(
        self,
        title: str,
        start_dt: datetime,
        end_dt: datetime,
        location: Optional[str] = None,
        description: Optional[str] = None,
        meeting_url: Optional[str] = None,
        contact_info: Optional[str] = None,
        event_uid: Optional[str] = None,
    ) -> str:
        """Формирует строковое iCalendar VCALENDAR представление события."""
        uid = event_uid or str(uuid.uuid4())
        cal = icalendar.Calendar()
        cal.add("prodid", "-//PersonalFamilyTasksBot//RU")
        cal.add("version", "2.0")

        event = icalendar.Event()
        event.add("uid", uid)
        event.add("summary", title)
        event.add("dtstart", ensure_tz(start_dt))
        event.add("dtend", ensure_tz(end_dt))
        event.add("status", "CONFIRMED")

        if location:
            event.add("location", location)

        full_desc = self._build_event_description(description, contact_info, meeting_url)
        if full_desc:
            event.add("description", full_desc)

        if meeting_url:
            event.add("url", meeting_url)

        cal.add_component(event)
        return cal.to_ical().decode("utf-8")

    def _find_target_calendar(self) -> Optional[Any]:
        """Подключается к CalDAV и возвращает целевой календарь (или None, если календарей нет)."""
        client = self._get_dav_client()
        principal = client.principal()
        calendars = principal.calendars()
        if not calendars:
            logger.error("В CalDAV не найдено ни одного календаря для учетной записи %s.", self.username)
            return None

        if self.calendar_name:
            for c in calendars:
                c_name = self._get_calendar_name(c)
                if c_name.strip().lower() == self.calendar_name.lower():
                    return c
        return calendars[0]

    def _sync_create_event(
        self,
        title: str,
        start_dt: datetime,
        end_dt: Optional[datetime] = None,
        location: Optional[str] = None,
        description: Optional[str] = None,
        meeting_url: Optional[str] = None,
        contact_info: Optional[str] = None,
    ) -> Optional[Dict[str, str]]:
        """Синхронный вызов CalDAV API для создания события."""
        if not self.is_enabled:
            return None

        actual_start = ensure_tz(start_dt)
        actual_end = ensure_tz(end_dt) if end_dt else (actual_start + timedelta(hours=1))

        event_uid = str(uuid.uuid4())
        ical_str = self._build_ical_event(
            title=title,
            start_dt=actual_start,
            end_dt=actual_end,
            location=location,
            description=description,
            meeting_url=meeting_url,
            contact_info=contact_info,
            event_uid=event_uid,
        )

        try:
            target_cal = self._find_target_calendar()
            if not target_cal:
                return None

            saved_event = target_cal.save_event(ical_str)
            event_url = str(getattr(saved_event, "url", "") or "")
            logger.info(
                "✅ Событие '%s' успешно сохранено в Apple/CalDAV календарь: UID=%s URL=%s",
                title,
                event_uid,
                event_url,
            )
            return {
                "uid": event_uid,
                "url": event_url,
            }
        except Exception as e:
            logger.error("Ошибка при сохранении события в CalDAV (%s): %s", self.url, e)
            return None

    def _sync_update_event(
        self,
        event_uid: str,
        title: str,
        start_dt: datetime,
        end_dt: Optional[datetime] = None,
        location: Optional[str] = None,
        description: Optional[str] = None,
        meeting_url: Optional[str] = None,
        contact_info: Optional[str] = None,
        event_url: Optional[str] = None,
    ) -> Optional[Dict[str, str]]:
        """Синхронный вызов CalDAV API для обновления существующего события по URL или UID."""
        if not self.is_enabled or (not event_uid and not event_url):
            return None

        actual_start = ensure_tz(start_dt)
        actual_end = ensure_tz(end_dt) if end_dt else (actual_start + timedelta(hours=1))

        try:
            target_cal = self._find_target_calendar()
            if not target_cal:
                return None

            existing_event = None
            if event_url:
                try:
                    existing_event = target_cal.event_by_url(event_url)
                except Exception as url_err:
                    logger.debug(
                        "Не удалось получить событие CalDAV по URL '%s' (%s), пробуем по UID '%s'.",
                        event_url,
                        url_err,
                        event_uid,
                    )

            if existing_event is None and event_uid:
                try:
                    existing_event = target_cal.get_event_by_uid(event_uid)
                except Exception as uid_err:
                    logger.warning(
                        "Не удалось найти событие CalDAV по UID '%s' для обновления: %s",
                        event_uid,
                        uid_err,
                    )
                    return None

            if existing_event is None:
                return None

            comp = getattr(existing_event, "icalendar_component", None)
            if comp is not None:
                for key in ("SUMMARY", "DTSTART", "DTEND", "LOCATION", "DESCRIPTION", "URL"):
                    comp.pop(key, None)

                comp.add("summary", title)
                comp.add("dtstart", actual_start)
                comp.add("dtend", actual_end)

                if location:
                    comp.add("location", location)

                full_desc = self._build_event_description(description, contact_info, meeting_url)
                if full_desc:
                    comp.add("description", full_desc)

                if meeting_url:
                    comp.add("url", meeting_url)
            else:
                existing_event.data = self._build_ical_event(
                    title=title,
                    start_dt=actual_start,
                    end_dt=actual_end,
                    location=location,
                    description=description,
                    meeting_url=meeting_url,
                    contact_info=contact_info,
                    event_uid=event_uid,
                )

            existing_event.save()
            updated_url = str(getattr(existing_event, "url", "") or event_url or "")
            resolved_uid = event_uid or (str(comp.get("UID", "")) if comp is not None else "")
            logger.info(
                "✅ Событие '%s' успешно обновлено в Apple/CalDAV календаре: UID=%s URL=%s",
                title,
                resolved_uid,
                updated_url,
            )
            return {
                "uid": resolved_uid,
                "url": updated_url,
            }
        except Exception as e:
            logger.error("Ошибка при обновлении события '%s' в CalDAV (%s): %s", event_uid, self.url, e)
            return None

    async def create_event(
        self,
        title: str,
        start_dt: datetime,
        end_dt: Optional[datetime] = None,
        location: Optional[str] = None,
        description: Optional[str] = None,
        meeting_url: Optional[str] = None,
        contact_info: Optional[str] = None,
    ) -> Optional[Dict[str, str]]:
        """
        Асинхронно создает событие в CalDAV календаре, выполняя сетевые запросы
        в отдельном потоке во избежание блокировки asyncio event loop.
        """
        if not self.is_enabled:
            return None

        return await asyncio.to_thread(
            self._sync_create_event,
            title=title,
            start_dt=start_dt,
            end_dt=end_dt,
            location=location,
            description=description,
            meeting_url=meeting_url,
            contact_info=contact_info,
        )

    async def update_event(
        self,
        event_uid: str,
        title: str,
        start_dt: datetime,
        end_dt: Optional[datetime] = None,
        location: Optional[str] = None,
        description: Optional[str] = None,
        meeting_url: Optional[str] = None,
        contact_info: Optional[str] = None,
        event_url: Optional[str] = None,
    ) -> Optional[Dict[str, str]]:
        """
        Асинхронно обновляет существующее событие в CalDAV календаре, выполняя сетевые
        запросы в отдельном потоке.
        """
        if not self.is_enabled or (not event_uid and not event_url):
            return None

        return await asyncio.to_thread(
            self._sync_update_event,
            event_uid=event_uid,
            title=title,
            start_dt=start_dt,
            end_dt=end_dt,
            location=location,
            description=description,
            meeting_url=meeting_url,
            contact_info=contact_info,
            event_url=event_url,
        )
