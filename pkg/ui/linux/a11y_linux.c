// Optional AT-SPI2 D-Bus accessibility adapter for Linux (pkg/ui/linux/a11y_linux.c).
// Active when Wayland/XCB shell headers and <dbus/dbus.h> are installed
// (UI_LINUX_HAS_ATSPI == 1). Registers the application root and node objects on the
// accessibility bus returned by org.a11y.Bus.GetAddress, embeds the root in the registry, answers
// org.a11y.atspi.Accessible/Component/Action/Text/Application + org.freedesktop.DBus.Properties
// queries on a private dispatch thread, and emits siiva{sv} AT-SPI object events.
#define _POSIX_C_SOURCE 200809L
#include "ui_linux.h"
#include <errno.h>

#if UI_LINUX_HAS_ATSPI
UI_LINUX_DEP_LIB("dbus-1");
#include <dbus/dbus.h>
#include "../ui_ime.h"
#include <pthread.h>
#include <stdatomic.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define A11Y_ROOT_PATH "/org/a11y/atspi/accessible/root"
#define A11Y_NODE_PREFIX "/org/a11y/atspi/accessible/"

// AT-SPI role discriminants (atspi-constants.h, current stable numbering).
enum {
    ROLE_INVALID = 0u, ROLE_CHECK_BOX = 7u, ROLE_DIALOG = 16u, ROLE_FILLER = 20u,
    ROLE_FRAME = 23u, ROLE_IMAGE = 27u, ROLE_LABEL = 29u, ROLE_LIST = 31u,
    ROLE_LIST_ITEM = 32u, ROLE_PANEL = 39u, ROLE_BUTTON = 43u, ROLE_RADIO_BUTTON = 44u,
    ROLE_SCROLL_PANE = 49u, ROLE_TABLE = 55u, ROLE_APPLICATION = 75u, ROLE_EMBEDDED = 78u,
    ROLE_ENTRY = 79u, ROLE_HEADING = 83u,
};
// AT-SPI state bit positions packed into two uint32 words (GetState -> au).
enum {
    ST_ACTIVE = 1u, ST_CHECKED = 4u, ST_EDITABLE = 7u, ST_ENABLED = 8u, ST_FOCUSABLE = 11u,
    ST_FOCUSED = 12u, ST_PRESSED = 20u, ST_SELECTABLE = 22u, ST_SELECTED = 23u,
    ST_SENSITIVE = 24u, ST_SHOWING = 25u, ST_VISIBLE = 30u, ST_INDETERMINATE = 32u,
};

typedef struct UiLinuxA11yEntry {
    UiA11yNode node;
    char      *label;
    char      *value;
} UiLinuxA11yEntry;

typedef void (*UiLinuxA11yActionFn)(uint64_t node_id, void *ctx);

struct UiLinuxA11y {
    DBusConnection   *bus;
    char              bus_name[128];
    UiLinuxA11yEntry *entries;
    uint32_t          len;
    uint32_t          cap;
    uint64_t          focus_id;
    int32_t           app_id;
    char              title[256];
    char              address[512];
    pthread_mutex_t   mu;
    pthread_t         thread;
    atomic_bool       stop;
    bool              thread_started;
    UiLinuxA11yActionFn action_cb;
    void             *action_ctx;
};

static pthread_once_t g_dbus_threads_once = PTHREAD_ONCE_INIT;
static void a11y_dbus_threads_init(void) { dbus_threads_init_default(); }

static char *dup_utf8_slice(const uint8_t *bytes, uint64_t total, uint32_t at, uint32_t len) {
    if (!bytes || len == 0u) return NULL;
    uint64_t start = (uint64_t)at;
    uint64_t span = (uint64_t)len;
    if (start > total || span > total - start || span >= (uint64_t)SIZE_MAX) return NULL;
    const uint8_t *p = bytes + start;
    const uint8_t *nul = memchr(p, 0, (size_t)span);
    size_t raw = nul ? (size_t)(nul - p) : (size_t)span;
    size_t valid = ui_utf8_clamp(p, raw, raw);
    if (valid == 0u) return NULL;
    char *out = malloc(valid + 1u);
    if (!out) return NULL;
    memcpy(out, p, valid);
    out[valid] = '\0';
    return out;
}

static uint32_t a11y_role(uint8_t role) {
    switch (role) {
        case UI_A11Y_ROLE_GRID:        return ROLE_TABLE;
        case UI_A11Y_ROLE_SCROLL_VIEW: return ROLE_SCROLL_PANE;
        case UI_A11Y_ROLE_LIST:        return ROLE_LIST;
        case UI_A11Y_ROLE_LIST_ITEM:   return ROLE_LIST_ITEM;
        case UI_A11Y_ROLE_HEADING:     return ROLE_HEADING;
        case UI_A11Y_ROLE_LABEL:       return ROLE_LABEL;
        case UI_A11Y_ROLE_BUTTON:      return ROLE_BUTTON;
        case UI_A11Y_ROLE_TEXT_FIELD:  return ROLE_ENTRY;
        case UI_A11Y_ROLE_SWITCH:      return ROLE_CHECK_BOX;
        case UI_A11Y_ROLE_DIALOG:      return ROLE_DIALOG;
        case UI_A11Y_ROLE_EMBED:       return ROLE_EMBEDDED;
        case UI_A11Y_ROLE_RADIO_BUTTON:return ROLE_RADIO_BUTTON;
        case UI_A11Y_ROLE_IMAGE:       return ROLE_IMAGE;
        case UI_A11Y_ROLE_GROUP:       return ROLE_PANEL;
        default:                       return ROLE_PANEL;
    }
}

static const char *a11y_role_name(uint8_t role) {
    switch (role) {
        case UI_A11Y_ROLE_GRID:        return "table";
        case UI_A11Y_ROLE_SCROLL_VIEW: return "scroll pane";
        case UI_A11Y_ROLE_LIST:        return "list";
        case UI_A11Y_ROLE_LIST_ITEM:   return "list item";
        case UI_A11Y_ROLE_HEADING:     return "heading";
        case UI_A11Y_ROLE_LABEL:       return "label";
        case UI_A11Y_ROLE_BUTTON:      return "push button";
        case UI_A11Y_ROLE_TEXT_FIELD:  return "entry";
        case UI_A11Y_ROLE_SWITCH:      return "check box";
        case UI_A11Y_ROLE_DIALOG:      return "dialog";
        case UI_A11Y_ROLE_EMBED:       return "embedded";
        case UI_A11Y_ROLE_RADIO_BUTTON:return "radio button";
        case UI_A11Y_ROLE_IMAGE:       return "image";
        default:                       return "panel";
    }
}

static bool a11y_has_action(uint8_t role) {
    return role == UI_A11Y_ROLE_BUTTON || role == UI_A11Y_ROLE_SWITCH || role == UI_A11Y_ROLE_RADIO_BUTTON;
}

static bool a11y_has_text(uint8_t role) {
    switch (role) {
        case UI_A11Y_ROLE_LABEL: case UI_A11Y_ROLE_HEADING: case UI_A11Y_ROLE_TEXT_FIELD:
        case UI_A11Y_ROLE_BUTTON: case UI_A11Y_ROLE_SWITCH: case UI_A11Y_ROLE_RADIO_BUTTON:
        case UI_A11Y_ROLE_LIST_ITEM:
            return true;
        default:
            return false;
    }
}

static int32_t find_entry(const UiLinuxA11y *a, uint64_t id) {
    for (uint32_t i = 0; i < a->len; i++) {
        if (a->entries[i].node.id == id) return (int32_t)i;
    }
    return -1;
}

static void format_node_path(char *buf, size_t cap, uint64_t id) {
    if (id == 0uLL) snprintf(buf, cap, "%s", A11Y_ROOT_PATH);
    else snprintf(buf, cap, "%s%llu", A11Y_NODE_PREFIX, (unsigned long long)id);
}

static const char *entry_text(const UiLinuxA11yEntry *e) {
    if (!e) return "";
    if (e->node.role == UI_A11Y_ROLE_TEXT_FIELD) {
        if (e->value) return e->value;
        return e->label ? e->label : "";
    }
    return e->label ? e->label : "";
}

static uint32_t utf8_chars(const char *s) {
    uint32_t n = 0u;
    for (const unsigned char *p = (const unsigned char *)(s ? s : ""); *p; p++) {
        if ((*p & 0xC0u) != 0x80u) n++;
    }
    return n;
}

static uint32_t utf8_byte_at(const char *s, uint32_t cp) {
    uint32_t seen = 0u;
    const unsigned char *p = (const unsigned char *)(s ? s : "");
    while (*p) {
        if (seen == cp) return (uint32_t)(p - (const unsigned char *)(s ? s : ""));
        if ((*p & 0xC0u) != 0x80u) seen++;
        p++;
    }
    return (uint32_t)(p - (const unsigned char *)(s ? s : ""));
}

static char *utf8_slice_chars(const char *s, uint32_t start, uint32_t end) {
    const char *text = s ? s : "";
    uint32_t n = utf8_chars(text);
    if (start > n) start = n;
    if (end > n) end = n;
    if (end < start) end = start;
    uint32_t b0 = utf8_byte_at(text, start), b1 = utf8_byte_at(text, end);
    size_t len = (size_t)(b1 - b0);
    char *out = malloc(len + 1u);
    if (!out) return NULL;
    memcpy(out, text + b0, len);
    out[len] = '\0';
    return out;
}

static void send_reply(DBusConnection *bus, DBusMessage *reply) {
    if (!bus || !reply) return;
    // The dispatch thread flushes queued replies after the handler returns; flushing inside a
    // message handler can block until the dispatch iteration finishes.
    (void)dbus_connection_send(bus, reply, NULL);
    dbus_message_unref(reply);
}

static void send_error(DBusConnection *bus, DBusMessage *from, const char *name, const char *text) {
    DBusMessage *e = dbus_message_new_error(from, name, text);
    send_reply(bus, e);
}

static void append_ref(DBusMessageIter *it, const UiLinuxA11y *a, uint64_t id) {
    char path[96];
    format_node_path(path, sizeof(path), id);
    const char *bus = a->bus_name;
    const char *p = path;
    DBusMessageIter st;
    dbus_message_iter_open_container(it, DBUS_TYPE_STRUCT, NULL, &st);
    dbus_message_iter_append_basic(&st, DBUS_TYPE_STRING, &bus);
    dbus_message_iter_append_basic(&st, DBUS_TYPE_OBJECT_PATH, &p);
    dbus_message_iter_close_container(it, &st);
}

static void append_state(DBusMessageIter *it, const UiLinuxA11y *a, const UiLinuxA11yEntry *e, uint64_t id) {
    uint32_t words[2] = { 0u, 0u };
    #define SET_STATE(bit) do { uint32_t _b = (uint32_t)(bit); words[_b >> 5u] |= 1u << (_b & 31u); } while (0)
    if (!e) {
        words[0] |= (1u << ST_ENABLED) | (1u << ST_SENSITIVE) | (1u << ST_SHOWING) | (1u << ST_VISIBLE);
        if (a->focus_id != 0uLL) words[0] |= (1u << ST_ACTIVE);
    } else {
        bool disabled = (e->node.flags & UI_A11Y_FLAG_DISABLED) != 0u;
        if (!disabled) { SET_STATE(ST_ENABLED); SET_STATE(ST_SENSITIVE); }
        SET_STATE(ST_SHOWING); SET_STATE(ST_VISIBLE);
        uint8_t role = e->node.role;
        if (role == UI_A11Y_ROLE_BUTTON || role == UI_A11Y_ROLE_SWITCH || role == UI_A11Y_ROLE_RADIO_BUTTON
            || role == UI_A11Y_ROLE_TEXT_FIELD) SET_STATE(ST_FOCUSABLE);
        if (id != 0uLL && id == a->focus_id) { SET_STATE(ST_FOCUSED); SET_STATE(ST_ACTIVE); }
        if ((e->node.flags & UI_A11Y_FLAG_CHECKED) != 0u) { SET_STATE(ST_CHECKED); SET_STATE(ST_PRESSED); }
        if ((e->node.flags & UI_A11Y_FLAG_SELECTED) != 0u) SET_STATE(ST_SELECTED);
        if ((e->node.flags & UI_A11Y_FLAG_SELECTABLE) != 0u) SET_STATE(ST_SELECTABLE);
        if (role == UI_A11Y_ROLE_TEXT_FIELD && (e->node.flags & UI_A11Y_FLAG_READ_ONLY) == 0u) SET_STATE(ST_EDITABLE);
        if (role == UI_A11Y_ROLE_SWITCH && e->value && strcmp(e->value, "mixed") == 0) SET_STATE(ST_INDETERMINATE);
    }
    #undef SET_STATE
    DBusMessageIter arr;
    dbus_message_iter_open_container(it, DBUS_TYPE_ARRAY, "u", &arr);
    for (uint32_t i = 0u; i < 2u; i++) dbus_message_iter_append_basic(&arr, DBUS_TYPE_UINT32, &words[i]);
    dbus_message_iter_close_container(it, &arr);
}

static bool emit_atspi_signal(UiLinuxA11y *a, const char *path, const char *member,
                              const char *detail, int32_t d1, int32_t d2) {
    if (!a || !a->bus) return false;
    const char *det = detail ? detail : "";
    size_t dlen = strlen(det);
    if (ui_utf8_clamp((const uint8_t *)det, dlen, dlen) != dlen) return false;
    DBusMessage *msg = dbus_message_new_signal(path, "org.a11y.atspi.Event.Object", member);
    if (!msg) return false;
    DBusMessageIter it, var, dict;
    const char *empty = "";
    dbus_message_iter_init_append(msg, &it);
    bool ok = dbus_message_iter_append_basic(&it, DBUS_TYPE_STRING, &det)
           && dbus_message_iter_append_basic(&it, DBUS_TYPE_INT32, &d1)
           && dbus_message_iter_append_basic(&it, DBUS_TYPE_INT32, &d2);
    if (ok) {
        ok = dbus_message_iter_open_container(&it, DBUS_TYPE_VARIANT, "s", &var)
          && dbus_message_iter_append_basic(&var, DBUS_TYPE_STRING, &empty)
          && dbus_message_iter_close_container(&it, &var);
    }
    if (ok) {
        ok = dbus_message_iter_open_container(&it, DBUS_TYPE_ARRAY, "{sv}", &dict)
          && dbus_message_iter_close_container(&it, &dict);
    }
    if (ok) ok = dbus_connection_send(a->bus, msg, NULL) != FALSE;
    dbus_message_unref(msg);
    return ok;
}

// Counts and fills up to `cap` direct children of `parent` (0 = root), returning the total.
static uint32_t child_refs(const UiLinuxA11y *a, uint64_t parent, uint64_t *ids, uint32_t cap) {
    uint32_t total = 0u;
    for (uint32_t i = 0u; i < a->len; i++) {
        if (a->entries[i].node.parent != parent) continue;
        if (ids && total < cap) ids[total] = a->entries[i].node.id;
        total++;
    }
    return total;
}

static uint32_t read_u32(DBusMessageIter *it) {
    uint32_t v = 0u;
    if (dbus_message_iter_get_arg_type(it) == DBUS_TYPE_UINT32) dbus_message_iter_get_basic(it, &v);
    return v;
}

static int32_t read_i32(DBusMessageIter *it) {
    int32_t v = 0;
    if (dbus_message_iter_get_arg_type(it) == DBUS_TYPE_INT32) dbus_message_iter_get_basic(it, &v);
    return v;
}

static const char *read_str(DBusMessageIter *it) {
    const char *s = NULL;
    if (dbus_message_iter_get_arg_type(it) == DBUS_TYPE_STRING) {
        dbus_message_iter_get_basic(it, &s);
    }
    return s ? s : "";
}

static bool add_interface(DBusMessageIter *arr, const char *name) {
    return dbus_message_iter_append_basic(arr, DBUS_TYPE_STRING, &name) != FALSE;
}

static void a11y_property_get(DBusConnection *bus, DBusMessage *msg, UiLinuxA11y *a, uint64_t id,
                              const UiLinuxA11yEntry *e, const char *iface, const char *prop) {
    DBusMessage *reply = dbus_message_new_method_return(msg);
    if (!reply) return;
    DBusMessageIter it, var;
    dbus_message_iter_init_append(reply, &it);
    const char *sval = NULL;
    int32_t ival = 0;
    bool is_string = false, is_parent = false, is_int = false;
    const char *iface_name = iface ? iface : "";
    if (strcmp(iface_name, "org.a11y.atspi.Application") == 0) {
        if (strcmp(prop, "ToolkitName") == 0) { sval = "Blood UI"; is_string = true; }
        else if (strcmp(prop, "Version") == 0 || strcmp(prop, "ToolkitVersion") == 0) { sval = "0.1"; is_string = true; }
        else if (strcmp(prop, "AtspiVersion") == 0) { sval = "2.1"; is_string = true; }
        else if (strcmp(prop, "Id") == 0) { ival = a->app_id; is_int = true; }
        else if (strcmp(prop, "InterfaceVersion") == 0) { ival = 1; is_int = true; }
        else { dbus_message_unref(reply); send_error(bus, msg, DBUS_ERROR_UNKNOWN_PROPERTY, "unknown property"); return; }
    } else {
        if (strcmp(prop, "Name") == 0) {
            sval = e ? (e->label ? e->label : "") : a->title;
            is_string = true;
        } else if (strcmp(prop, "Description") == 0 || strcmp(prop, "HelpText") == 0) {
            sval = ""; is_string = true;
        } else if (strcmp(prop, "Locale") == 0) {
            sval = "C"; is_string = true;
        } else if (strcmp(prop, "Parent") == 0) {
            is_parent = true;
        } else if (strcmp(prop, "AccessibleId") == 0) {
            if (!e) { sval = "root"; is_string = true; }
            else {
                static _Thread_local char idbuf[32];
                snprintf(idbuf, sizeof(idbuf), "%llu", (unsigned long long)id);
                sval = idbuf; is_string = true;
            }
        } else if (strcmp(prop, "version") == 0 || strcmp(prop, "InterfaceVersion") == 0) {
            ival = 1; is_int = true;
        } else if (strcmp(prop, "ChildCount") == 0) {
            ival = (int32_t)child_refs(a, e ? id : 0uLL, NULL, 0u); is_int = true;
        } else if (strcmp(prop, "NActions") == 0) {
            ival = (e && a11y_has_action(e->node.role)) ? 1 : 0; is_int = true;
        } else if (strcmp(prop, "CharacterCount") == 0) {
            ival = e ? (int32_t)utf8_chars(entry_text(e)) : 0; is_int = true;
        } else if (strcmp(prop, "CaretOffset") == 0) {
            ival = e ? (int32_t)e->node.pos_in_set : 0; is_int = true;
        } else {
            dbus_message_unref(reply); send_error(bus, msg, DBUS_ERROR_UNKNOWN_PROPERTY, "unknown property"); return;
        }
    }
    if (is_parent) {
        dbus_message_iter_open_container(&it, DBUS_TYPE_VARIANT, "(so)", &var);
        append_ref(&var, a, e ? e->node.parent : 0uLL);
        dbus_message_iter_close_container(&it, &var);
    } else if (is_string) {
        dbus_message_iter_open_container(&it, DBUS_TYPE_VARIANT, "s", &var);
        dbus_message_iter_append_basic(&var, DBUS_TYPE_STRING, &sval);
        dbus_message_iter_close_container(&it, &var);
    } else if (is_int) {
        dbus_message_iter_open_container(&it, DBUS_TYPE_VARIANT, "i", &var);
        dbus_message_iter_append_basic(&var, DBUS_TYPE_INT32, &ival);
        dbus_message_iter_close_container(&it, &var);
    }
    send_reply(bus, reply);
}

static void a11y_property_get_all(DBusConnection *bus, DBusMessage *msg, UiLinuxA11y *a, uint64_t id,
                                  const UiLinuxA11yEntry *e, const char *iface) {
    DBusMessage *reply = dbus_message_new_method_return(msg);
    if (!reply) return;
    DBusMessageIter it, arr, entry, var;
    dbus_message_iter_init_append(reply, &it);
    dbus_message_iter_open_container(&it, DBUS_TYPE_ARRAY, "{sv}", &arr);
    const char *iface_name = iface ? iface : "";
    #define ADD_STR(k, v) do { \
        const char *key_ = (k); const char *val_ = (v); \
        dbus_message_iter_open_container(&arr, DBUS_TYPE_DICT_ENTRY, NULL, &entry); \
        dbus_message_iter_append_basic(&entry, DBUS_TYPE_STRING, &key_); \
        dbus_message_iter_open_container(&entry, DBUS_TYPE_VARIANT, "s", &var); \
        dbus_message_iter_append_basic(&var, DBUS_TYPE_STRING, &val_); \
        dbus_message_iter_close_container(&entry, &var); \
        dbus_message_iter_close_container(&arr, &entry); \
    } while (0)
    #define ADD_I32(k, v) do { \
        const char *key_ = (k); int32_t val_ = (v); \
        dbus_message_iter_open_container(&arr, DBUS_TYPE_DICT_ENTRY, NULL, &entry); \
        dbus_message_iter_append_basic(&entry, DBUS_TYPE_STRING, &key_); \
        dbus_message_iter_open_container(&entry, DBUS_TYPE_VARIANT, "i", &var); \
        dbus_message_iter_append_basic(&var, DBUS_TYPE_INT32, &val_); \
        dbus_message_iter_close_container(&entry, &var); \
        dbus_message_iter_close_container(&arr, &entry); \
    } while (0)
    #define ADD_U32(k, v) do { \
        const char *key_ = (k); uint32_t val_ = (v); \
        dbus_message_iter_open_container(&arr, DBUS_TYPE_DICT_ENTRY, NULL, &entry); \
        dbus_message_iter_append_basic(&entry, DBUS_TYPE_STRING, &key_); \
        dbus_message_iter_open_container(&entry, DBUS_TYPE_VARIANT, "u", &var); \
        dbus_message_iter_append_basic(&var, DBUS_TYPE_UINT32, &val_); \
        dbus_message_iter_close_container(&entry, &var); \
        dbus_message_iter_close_container(&arr, &entry); \
    } while (0)
    if (strcmp(iface_name, "org.a11y.atspi.Application") == 0) {
        ADD_STR("ToolkitName", "Blood UI");
        ADD_STR("Version", "0.1");
        ADD_STR("ToolkitVersion", "0.1");
        ADD_STR("AtspiVersion", "2.1");
        ADD_I32("Id", a->app_id);
        ADD_U32("InterfaceVersion", 1u);
    } else if (strcmp(iface_name, "org.a11y.atspi.Accessible") == 0) {
        ADD_U32("version", 1u);
        if (e) { ADD_STR("Name", e->label ? e->label : ""); ADD_STR("Description", ""); }
        else {
            ADD_STR("Name", a->title);
            ADD_STR("Description", "");
        }
        ADD_I32("ChildCount", (int32_t)child_refs(a, e ? id : 0uLL, NULL, 0u));
        ADD_STR("Locale", "C");
        ADD_STR("AccessibleId", e ? "" : "root");
        ADD_STR("HelpText", "");
    } else if (strcmp(iface_name, "org.a11y.atspi.Component") == 0) {
        ADD_U32("version", 1u);
    } else if (strcmp(iface_name, "org.a11y.atspi.Action") == 0) {
        ADD_U32("version", 1u);
        ADD_I32("NActions", (e && a11y_has_action(e->node.role)) ? 1 : 0);
    } else if (strcmp(iface_name, "org.a11y.atspi.Text") == 0) {
        ADD_U32("version", 1u);
        ADD_I32("CharacterCount", e ? (int32_t)utf8_chars(entry_text(e)) : 0);
        ADD_I32("CaretOffset", e ? (int32_t)e->node.pos_in_set : 0);
    } else if (strcmp(iface_name, "org.a11y.atspi.Socket") == 0) {
        ADD_U32("version", 1u);
    }
    #undef ADD_STR
    #undef ADD_I32
    #undef ADD_U32
    dbus_message_iter_close_container(&it, &arr);
    send_reply(bus, reply);
}

static DBusHandlerResult a11y_message(DBusConnection *bus, DBusMessage *msg, void *user_data) {
    UiLinuxA11y *a = user_data;
    if (!a || dbus_message_get_type(msg) != DBUS_MESSAGE_TYPE_METHOD_CALL) return DBUS_HANDLER_RESULT_NOT_YET_HANDLED;
    const char *path = dbus_message_get_path(msg);
    const char *iface = dbus_message_get_interface(msg);
    const char *member = dbus_message_get_member(msg);
    if (!path || !iface || !member) return DBUS_HANDLER_RESULT_NOT_YET_HANDLED;
    bool is_root = strcmp(path, A11Y_ROOT_PATH) == 0;
    uint64_t id = 0uLL;
    if (!is_root) {
        size_t plen = strlen(A11Y_NODE_PREFIX);
        if (strncmp(path, A11Y_NODE_PREFIX, plen) != 0) return DBUS_HANDLER_RESULT_NOT_YET_HANDLED;
        char *end = NULL;
        unsigned long long parsed = strtoull(path + plen, &end, 10);
        if (!end || *end != '\0' || parsed == 0uLL) return DBUS_HANDLER_RESULT_HANDLED;
        id = (uint64_t)parsed;
    }
    pthread_mutex_lock(&a->mu);
    int32_t ix = is_root ? -1 : find_entry(a, id);
    if (!is_root && ix < 0) {
        pthread_mutex_unlock(&a->mu);
        send_error(bus, msg, "org.freedesktop.DBus.Error.UnknownObject", "no such accessible");
        return DBUS_HANDLER_RESULT_HANDLED;
    }
    UiLinuxA11yEntry *e = ix >= 0 ? &a->entries[ix] : NULL;
    DBusMessageIter it;
    dbus_message_iter_init(msg, &it);

    if (strcmp(iface, "org.freedesktop.DBus.Properties") == 0) {
        if (strcmp(member, "Get") == 0) {
            const char *in_iface = read_str(&it);
            dbus_message_iter_next(&it);
            const char *prop = read_str(&it);
            a11y_property_get(bus, msg, a, id, e, in_iface, prop);
        } else if (strcmp(member, "GetAll") == 0) {
            const char *in_iface = read_str(&it);
            a11y_property_get_all(bus, msg, a, id, e, in_iface);
        } else if (strcmp(member, "Set") == 0) {
            const char *in_iface = read_str(&it); dbus_message_iter_next(&it);
            const char *prop = read_str(&it); dbus_message_iter_next(&it);
            bool ok = false;
            if (strcmp(in_iface, "org.a11y.atspi.Application") == 0 && strcmp(prop, "Id") == 0
                && dbus_message_iter_get_arg_type(&it) == DBUS_TYPE_VARIANT) {
                DBusMessageIter var;
                dbus_message_iter_recurse(&it, &var);
                if (dbus_message_iter_get_arg_type(&var) == DBUS_TYPE_INT32) {
                    dbus_message_iter_get_basic(&var, &a->app_id);
                    ok = true;
                }
            }
            pthread_mutex_unlock(&a->mu);
            if (!ok) send_error(bus, msg, DBUS_ERROR_PROPERTY_READ_ONLY, "property is read-only");
            else send_reply(bus, dbus_message_new_method_return(msg));
            return DBUS_HANDLER_RESULT_HANDLED;
        } else {
            pthread_mutex_unlock(&a->mu);
            send_error(bus, msg, DBUS_ERROR_UNKNOWN_METHOD, "unknown Properties method");
            return DBUS_HANDLER_RESULT_HANDLED;
        }
    } else if (strcmp(iface, "org.a11y.atspi.Accessible") == 0) {
        DBusMessage *reply = dbus_message_new_method_return(msg);
        if (!reply) { pthread_mutex_unlock(&a->mu); return DBUS_HANDLER_RESULT_HANDLED; }
        DBusMessageIter out, arr;
        dbus_message_iter_init_append(reply, &out);
        if (strcmp(member, "GetChildAtIndex") == 0) {
            int32_t want = read_i32(&it);
            uint64_t parent = is_root ? 0uLL : id;
            uint32_t n = child_refs(a, parent, NULL, 0u);
            if (want < 0 || (uint32_t)want >= n) append_ref(&out, a, 0uLL);
            else {
                uint64_t *ids = malloc((size_t)n * sizeof(uint64_t));
                if (ids) {
                    (void)child_refs(a, parent, ids, n);
                    append_ref(&out, a, ids[(uint32_t)want]);
                    free(ids);
                } else append_ref(&out, a, 0uLL);
            }
        } else if (strcmp(member, "GetChildren") == 0) {
            uint64_t parent = is_root ? 0uLL : id;
            uint32_t n = child_refs(a, parent, NULL, 0u);
            uint64_t *ids = n ? malloc((size_t)n * sizeof(uint64_t)) : NULL;
            uint32_t have = ids ? child_refs(a, parent, ids, n) : 0u;
            dbus_message_iter_open_container(&out, DBUS_TYPE_ARRAY, "(so)", &arr);
            for (uint32_t i = 0u; i < have; i++) append_ref(&arr, a, ids[i]);
            dbus_message_iter_close_container(&out, &arr);
            free(ids);
        } else if (strcmp(member, "GetIndexInParent") == 0) {
            int32_t index = 0;
            if (!is_root) {
                uint64_t parent = e->node.parent;
                uint64_t *ids = a->len ? malloc((size_t)a->len * sizeof(uint64_t)) : NULL;
                uint32_t n = ids ? child_refs(a, parent, ids, a->len) : 0u;
                index = -1;
                for (uint32_t i = 0u; i < n; i++) if (ids[i] == id) { index = (int32_t)i; break; }
                free(ids);
            }
            dbus_message_iter_append_basic(&out, DBUS_TYPE_INT32, &index);
        } else if (strcmp(member, "GetRole") == 0) {
            uint32_t role = e ? a11y_role(e->node.role) : ROLE_APPLICATION;
            dbus_message_iter_append_basic(&out, DBUS_TYPE_UINT32, &role);
        } else if (strcmp(member, "GetRoleName") == 0 || strcmp(member, "GetLocalizedRoleName") == 0) {
            const char *name = e ? a11y_role_name(e->node.role) : "application";
            dbus_message_iter_append_basic(&out, DBUS_TYPE_STRING, &name);
        } else if (strcmp(member, "GetState") == 0) {
            append_state(&out, a, e, id);
        } else if (strcmp(member, "GetAttributes") == 0) {
            dbus_message_iter_open_container(&out, DBUS_TYPE_ARRAY, "{ss}", &arr);
            dbus_message_iter_close_container(&out, &arr);
        } else if (strcmp(member, "GetApplication") == 0) {
            append_ref(&out, a, 0uLL);
        } else if (strcmp(member, "GetInterfaces") == 0) {
            dbus_message_iter_open_container(&out, DBUS_TYPE_ARRAY, "s", &arr);
            add_interface(&arr, "org.a11y.atspi.Accessible");
            if (!e) {
                add_interface(&arr, "org.a11y.atspi.Application");
                add_interface(&arr, "org.a11y.atspi.Component");
                add_interface(&arr, "org.a11y.atspi.Socket");
            } else {
                add_interface(&arr, "org.a11y.atspi.Component");
                if (a11y_has_action(e->node.role)) add_interface(&arr, "org.a11y.atspi.Action");
                if (a11y_has_text(e->node.role)) add_interface(&arr, "org.a11y.atspi.Text");
            }
            dbus_message_iter_close_container(&out, &arr);
        } else if (strcmp(member, "GetRelationSet") == 0) {
            dbus_message_iter_open_container(&out, DBUS_TYPE_ARRAY, "(ua(so))", &arr);
            dbus_message_iter_close_container(&out, &arr);
        } else {
            dbus_message_unref(reply);
            pthread_mutex_unlock(&a->mu);
            send_error(bus, msg, DBUS_ERROR_UNKNOWN_METHOD, "unknown Accessible method");
            return DBUS_HANDLER_RESULT_HANDLED;
        }
        send_reply(bus, reply);
    } else if (strcmp(iface, "org.a11y.atspi.Component") == 0) {
        DBusMessage *reply = dbus_message_new_method_return(msg);
        if (!reply) { pthread_mutex_unlock(&a->mu); return DBUS_HANDLER_RESULT_HANDLED; }
        DBusMessageIter out;
        dbus_message_iter_init_append(reply, &out);
        int32_t x = e ? (int32_t)e->node.x : 0, y = e ? (int32_t)e->node.y : 0;
        int32_t w = e ? (int32_t)e->node.w : 0, h = e ? (int32_t)e->node.h : 0;
        if (strcmp(member, "GetExtents") == 0) {
            (void)read_u32(&it);
            dbus_message_iter_append_basic(&out, DBUS_TYPE_INT32, &x);
            dbus_message_iter_append_basic(&out, DBUS_TYPE_INT32, &y);
            dbus_message_iter_append_basic(&out, DBUS_TYPE_INT32, &w);
            dbus_message_iter_append_basic(&out, DBUS_TYPE_INT32, &h);
        } else if (strcmp(member, "GetPosition") == 0) {
            (void)read_u32(&it);
            dbus_message_iter_append_basic(&out, DBUS_TYPE_INT32, &x);
            dbus_message_iter_append_basic(&out, DBUS_TYPE_INT32, &y);
        } else if (strcmp(member, "GetSize") == 0) {
            dbus_message_iter_append_basic(&out, DBUS_TYPE_INT32, &w);
            dbus_message_iter_append_basic(&out, DBUS_TYPE_INT32, &h);
        } else if (strcmp(member, "Contains") == 0) {
            int32_t px = read_i32(&it); dbus_message_iter_next(&it);
            int32_t py = read_i32(&it); dbus_message_iter_next(&it);
            (void)read_u32(&it);
            dbus_bool_t inside = e && px >= x && py >= y && px < x + w && py < y + h;
            dbus_message_iter_append_basic(&out, DBUS_TYPE_BOOLEAN, &inside);
        } else if (strcmp(member, "GetAccessibleAtPoint") == 0) {
            int32_t px = read_i32(&it); dbus_message_iter_next(&it);
            int32_t py = read_i32(&it); dbus_message_iter_next(&it);
            (void)read_u32(&it);
            uint64_t hit = 0uLL;
            for (uint32_t i = a->len; i-- > 0u; ) {
                const UiA11yNode *n = &a->entries[i].node;
                if (px >= (int32_t)n->x && py >= (int32_t)n->y && px < (int32_t)(n->x + n->w) && py < (int32_t)(n->y + n->h)) {
                    hit = n->id;
                    break;
                }
            }
            append_ref(&out, a, hit);
        } else if (strcmp(member, "GetLayer") == 0) {
            uint32_t layer = (e && e->node.role == UI_A11Y_ROLE_DIALOG) ? 8u : 3u;
            dbus_message_iter_append_basic(&out, DBUS_TYPE_UINT32, &layer);
        } else if (strcmp(member, "GetMDIZOrder") == 0) {
            double zero = 0.0;
            dbus_message_iter_append_basic(&out, DBUS_TYPE_DOUBLE, &zero);
        } else if (strcmp(member, "GetAlpha") == 0) {
            double one = 1.0;
            dbus_message_iter_append_basic(&out, DBUS_TYPE_DOUBLE, &one);
        } else if (strcmp(member, "GrabFocus") == 0 || strcmp(member, "SetExtents") == 0
                   || strcmp(member, "SetPosition") == 0 || strcmp(member, "SetSize") == 0
                   || strcmp(member, "ScrollTo") == 0 || strcmp(member, "ScrollToPoint") == 0) {
            dbus_bool_t no = FALSE;
            dbus_message_iter_append_basic(&out, DBUS_TYPE_BOOLEAN, &no);
        } else {
            dbus_message_unref(reply);
            pthread_mutex_unlock(&a->mu);
            send_error(bus, msg, DBUS_ERROR_UNKNOWN_METHOD, "unknown Component method");
            return DBUS_HANDLER_RESULT_HANDLED;
        }
        send_reply(bus, reply);
    } else if (strcmp(iface, "org.a11y.atspi.Action") == 0) {
        bool have = e && a11y_has_action(e->node.role);
        const char *name = (e && e->node.role == UI_A11Y_ROLE_BUTTON) ? "click" : "toggle";
        DBusMessage *reply = dbus_message_new_method_return(msg);
        if (!reply) { pthread_mutex_unlock(&a->mu); return DBUS_HANDLER_RESULT_HANDLED; }
        DBusMessageIter out;
        dbus_message_iter_init_append(reply, &out);
        if (strcmp(member, "GetActions") == 0) {
            DBusMessageIter arr, st;
            dbus_message_iter_open_container(&out, DBUS_TYPE_ARRAY, "(sss)", &arr);
            if (have) {
                const char *desc = "", *key = "";
                dbus_message_iter_open_container(&arr, DBUS_TYPE_STRUCT, NULL, &st);
                dbus_message_iter_append_basic(&st, DBUS_TYPE_STRING, &name);
                dbus_message_iter_append_basic(&st, DBUS_TYPE_STRING, &desc);
                dbus_message_iter_append_basic(&st, DBUS_TYPE_STRING, &key);
                dbus_message_iter_close_container(&arr, &st);
            }
            dbus_message_iter_close_container(&out, &arr);
        } else if (strcmp(member, "GetName") == 0 || strcmp(member, "GetLocalizedName") == 0) {
            int32_t index = read_i32(&it);
            const char *s = (have && index == 0) ? name : "";
            dbus_message_iter_append_basic(&out, DBUS_TYPE_STRING, &s);
        } else if (strcmp(member, "GetDescription") == 0) {
            int32_t index = read_i32(&it);
            const char *s = (have && index == 0 && e->label) ? e->label : "";
            dbus_message_iter_append_basic(&out, DBUS_TYPE_STRING, &s);
        } else if (strcmp(member, "GetKeyBinding") == 0) {
            (void)read_i32(&it);
            const char *s = "";
            dbus_message_iter_append_basic(&out, DBUS_TYPE_STRING, &s);
        } else if (strcmp(member, "DoAction") == 0) {
            int32_t index = read_i32(&it);
            bool ok = have && index == 0;
            UiLinuxA11yActionFn cb = a->action_cb;
            void *ctx = a->action_ctx;
            uint64_t action_id = id;
            dbus_bool_t yes = ok ? TRUE : FALSE;
            dbus_message_iter_append_basic(&out, DBUS_TYPE_BOOLEAN, &yes);
            send_reply(bus, reply);
            reply = NULL;
            pthread_mutex_unlock(&a->mu);
            if (ok && cb) cb(action_id, ctx);
            return DBUS_HANDLER_RESULT_HANDLED;
        } else {
            dbus_message_unref(reply);
            pthread_mutex_unlock(&a->mu);
            send_error(bus, msg, DBUS_ERROR_UNKNOWN_METHOD, "unknown Action method");
            return DBUS_HANDLER_RESULT_HANDLED;
        }
        send_reply(bus, reply);
    } else if (strcmp(iface, "org.a11y.atspi.Text") == 0) {
        const char *text = e ? entry_text(e) : "";
        uint32_t nchars = utf8_chars(text);
        DBusMessage *reply = dbus_message_new_method_return(msg);
        if (!reply) { pthread_mutex_unlock(&a->mu); return DBUS_HANDLER_RESULT_HANDLED; }
        DBusMessageIter out;
        dbus_message_iter_init_append(reply, &out);
        if (strcmp(member, "GetText") == 0) {
            int32_t start = read_i32(&it); dbus_message_iter_next(&it);
            int32_t end = read_i32(&it);
            char *s = utf8_slice_chars(text, start < 0 ? 0u : (uint32_t)start, end < 0 ? 0u : (uint32_t)end);
            const char *p = s ? s : "";
            dbus_message_iter_append_basic(&out, DBUS_TYPE_STRING, &p);
            free(s);
        } else if (strcmp(member, "GetCharacterAtOffset") == 0) {
            int32_t off = read_i32(&it);
            int32_t ch = -1;
            if (off >= 0 && (uint32_t)off < nchars) {
                char *s = utf8_slice_chars(text, (uint32_t)off, (uint32_t)off + 1u);
                if (s) {
                    const unsigned char *u = (const unsigned char *)s;
                    uint32_t cp = 0u;
                    if (u[0] < 0x80u) cp = u[0];
                    else if ((u[0] & 0xE0u) == 0xC0u) cp = ((uint32_t)(u[0] & 0x1Fu) << 6) | (uint32_t)(u[1] & 0x3Fu);
                    else if ((u[0] & 0xF0u) == 0xE0u) cp = ((uint32_t)(u[0] & 0x0Fu) << 12) | ((uint32_t)(u[1] & 0x3Fu) << 6) | (uint32_t)(u[2] & 0x3Fu);
                    else if ((u[0] & 0xF8u) == 0xF0u) cp = ((uint32_t)(u[0] & 0x07u) << 18) | ((uint32_t)(u[1] & 0x3Fu) << 12) | ((uint32_t)(u[2] & 0x3Fu) << 6) | (uint32_t)(u[3] & 0x3Fu);
                    ch = (int32_t)cp;
                    free(s);
                }
            }
            dbus_message_iter_append_basic(&out, DBUS_TYPE_INT32, &ch);
        } else if (strcmp(member, "GetStringAtOffset") == 0 || strcmp(member, "GetTextAtOffset") == 0
                   || strcmp(member, "GetTextBeforeOffset") == 0 || strcmp(member, "GetTextAfterOffset") == 0) {
            int32_t off = read_i32(&it); dbus_message_iter_next(&it);
            (void)read_u32(&it);
            uint32_t s0 = 0u, s1 = 0u;
            if (strcmp(member, "GetStringAtOffset") == 0) {
                s0 = off < 0 ? 0u : (uint32_t)off;
                if (s0 > nchars) s0 = nchars;
                s1 = s0 < nchars ? s0 + 1u : s0;
            } else if (strcmp(member, "GetTextBeforeOffset") == 0) {
                s1 = off < 0 ? 0u : (uint32_t)off;
                if (s1 > nchars) s1 = nchars;
            } else if (strcmp(member, "GetTextAfterOffset") == 0) {
                s0 = off < 0 ? 0u : (uint32_t)off;
                if (s0 > nchars) s0 = nchars;
                s1 = nchars;
            } else {
                size_t tl = strlen(text);
                char *whole = utf8_slice_chars(text, 0u, nchars);
                const char *p = whole ? whole : text;
                int32_t a0 = 0, a1 = (int32_t)nchars;
                dbus_message_iter_append_basic(&out, DBUS_TYPE_STRING, &p);
                dbus_message_iter_append_basic(&out, DBUS_TYPE_INT32, &a0);
                dbus_message_iter_append_basic(&out, DBUS_TYPE_INT32, &a1);
                free(whole);
                (void)tl;
                send_reply(bus, reply);
                pthread_mutex_unlock(&a->mu);
                return DBUS_HANDLER_RESULT_HANDLED;
            }
            char *s = utf8_slice_chars(text, s0, s1);
            const char *p = s ? s : "";
            int32_t a0 = (int32_t)s0, a1 = (int32_t)s1;
            dbus_message_iter_append_basic(&out, DBUS_TYPE_STRING, &p);
            dbus_message_iter_append_basic(&out, DBUS_TYPE_INT32, &a0);
            dbus_message_iter_append_basic(&out, DBUS_TYPE_INT32, &a1);
            free(s);
        } else if (strcmp(member, "SetCaretOffset") == 0 || strcmp(member, "AddSelection") == 0
                   || strcmp(member, "RemoveSelection") == 0 || strcmp(member, "SetSelection") == 0
                   || strcmp(member, "ScrollSubstringTo") == 0 || strcmp(member, "ScrollSubstringToPoint") == 0) {
            dbus_bool_t no = FALSE;
            dbus_message_iter_append_basic(&out, DBUS_TYPE_BOOLEAN, &no);
        } else if (strcmp(member, "GetNSelections") == 0) {
            int32_t zero = 0;
            dbus_message_iter_append_basic(&out, DBUS_TYPE_INT32, &zero);
        } else if (strcmp(member, "GetSelection") == 0) {
            int32_t zero = 0;
            dbus_message_iter_append_basic(&out, DBUS_TYPE_INT32, &zero);
            dbus_message_iter_append_basic(&out, DBUS_TYPE_INT32, &zero);
        } else if (strcmp(member, "GetCharacterExtents") == 0 || strcmp(member, "GetRangeExtents") == 0) {
            int32_t first = read_i32(&it); dbus_message_iter_next(&it);
            int32_t last = first;
            if (strcmp(member, "GetRangeExtents") == 0) { last = read_i32(&it); dbus_message_iter_next(&it); }
            else last = first + 1;
            if (first < 0) first = 0;
            if ((uint32_t)first > nchars) first = (int32_t)nchars;
            if (last < first) last = first;
            if ((uint32_t)last > nchars) last = (int32_t)nchars;
            int32_t cx = e ? (int32_t)e->node.x : 0, cy = e ? (int32_t)e->node.y : 0;
            int32_t cw = e ? (int32_t)e->node.w : 0, chh = e ? (int32_t)e->node.h : 0;
            int32_t rx = nchars ? cx + cw * first / (int32_t)nchars : cx;
            int32_t rw = nchars ? cw * (last - first) / (int32_t)nchars : 0;
            dbus_message_iter_append_basic(&out, DBUS_TYPE_INT32, &rx);
            dbus_message_iter_append_basic(&out, DBUS_TYPE_INT32, &cy);
            dbus_message_iter_append_basic(&out, DBUS_TYPE_INT32, &rw);
            dbus_message_iter_append_basic(&out, DBUS_TYPE_INT32, &chh);
        } else if (strcmp(member, "GetOffsetAtPoint") == 0) {
            int32_t zero = 0;
            dbus_message_iter_append_basic(&out, DBUS_TYPE_INT32, &zero);
        } else if (strcmp(member, "GetDefaultAttributes") == 0 || strcmp(member, "GetDefaultAttributeSet") == 0) {
            DBusMessageIter arr;
            dbus_message_iter_open_container(&out, DBUS_TYPE_ARRAY, "{ss}", &arr);
            dbus_message_iter_close_container(&out, &arr);
        } else if (strcmp(member, "GetAttributeValue") == 0) {
            const char *s = "";
            dbus_message_iter_append_basic(&out, DBUS_TYPE_STRING, &s);
        } else if (strcmp(member, "GetAttributes") == 0 || strcmp(member, "GetAttributeRun") == 0) {
            DBusMessageIter arr;
            dbus_message_iter_open_container(&out, DBUS_TYPE_ARRAY, "{ss}", &arr);
            dbus_message_iter_close_container(&out, &arr);
            int32_t z = 0;
            dbus_message_iter_append_basic(&out, DBUS_TYPE_INT32, &z);
            dbus_message_iter_append_basic(&out, DBUS_TYPE_INT32, &z);
        } else if (strcmp(member, "GetBoundedRanges") == 0) {
            DBusMessageIter arr;
            dbus_message_iter_open_container(&out, DBUS_TYPE_ARRAY, "(iisv)", &arr);
            dbus_message_iter_close_container(&out, &arr);
        } else {
            dbus_message_unref(reply);
            pthread_mutex_unlock(&a->mu);
            send_error(bus, msg, DBUS_ERROR_UNKNOWN_METHOD, "unknown Text method");
            return DBUS_HANDLER_RESULT_HANDLED;
        }
        send_reply(bus, reply);
    } else if (strcmp(iface, "org.a11y.atspi.Application") == 0) {
        DBusMessage *reply = dbus_message_new_method_return(msg);
        if (!reply) { pthread_mutex_unlock(&a->mu); return DBUS_HANDLER_RESULT_HANDLED; }
        DBusMessageIter out;
        dbus_message_iter_init_append(reply, &out);
        if (strcmp(member, "GetLocale") == 0) {
            const char *loc = "C";
            dbus_message_iter_append_basic(&out, DBUS_TYPE_STRING, &loc);
        } else if (strcmp(member, "GetApplicationBusAddress") == 0) {
            const char *addr = a->address;
            dbus_message_iter_append_basic(&out, DBUS_TYPE_STRING, &addr);
        } else {
            dbus_message_unref(reply);
            pthread_mutex_unlock(&a->mu);
            send_error(bus, msg, DBUS_ERROR_UNKNOWN_METHOD, "unknown Application method");
            return DBUS_HANDLER_RESULT_HANDLED;
        }
        send_reply(bus, reply);
    } else if (strcmp(iface, "org.a11y.atspi.Socket") == 0) {
        DBusMessage *reply = dbus_message_new_method_return(msg);
        if (reply) {
            if (strcmp(member, "Embed") == 0) {
                DBusMessageIter out;
                dbus_message_iter_init_append(reply, &out);
                append_ref(&out, a, 0uLL);
            }
            send_reply(bus, reply);
        }
    } else {
        send_error(bus, msg, DBUS_ERROR_UNKNOWN_INTERFACE, "unknown interface");
    }
    pthread_mutex_unlock(&a->mu);
    return DBUS_HANDLER_RESULT_HANDLED;
}

static DBusObjectPathVTable g_a11y_vtable = { .message_function = a11y_message };

static void *a11y_thread_main(void *arg) {
    UiLinuxA11y *a = arg;
    while (!atomic_load_explicit(&a->stop, memory_order_acquire)) {
        if (!dbus_connection_read_write_dispatch(a->bus, 100)) break;
    }
    return NULL;
}

UiLinuxA11y *ui_linux_a11y_create(const char *title) {
    (void)pthread_once(&g_dbus_threads_once, a11y_dbus_threads_init);
    UiLinuxA11y *a = calloc(1, sizeof(UiLinuxA11y));
    if (!a) return NULL;
    if (title && title[0]) snprintf(a->title, sizeof(a->title), "%s", title);
    else snprintf(a->title, sizeof(a->title), "blood-ui");
    if (pthread_mutex_init(&a->mu, NULL) != 0) { free(a); return NULL; }
    atomic_init(&a->stop, false);
    DBusError err;
    dbus_error_init(&err);
    DBusConnection *session = dbus_bus_get(DBUS_BUS_SESSION, &err);
    if (!session || dbus_error_is_set(&err)) {
        if (dbus_error_is_set(&err)) dbus_error_free(&err);
        if (session) dbus_connection_unref(session);
        pthread_mutex_destroy(&a->mu);
        free(a);
        errno = ENOSYS;
        return NULL;
    }
    dbus_connection_set_exit_on_disconnect(session, FALSE);
    DBusMessage *req = dbus_message_new_method_call("org.a11y.Bus", "/org/a11y/bus", "org.a11y.Bus", "GetAddress");
    DBusMessage *resp = req ? dbus_connection_send_with_reply_and_block(session, req, 2000, &err) : NULL;
    if (req) dbus_message_unref(req);
    const char *addr = NULL;
    if (resp && dbus_message_get_args(resp, &err, DBUS_TYPE_STRING, &addr, DBUS_TYPE_INVALID) && addr) {
        snprintf(a->address, sizeof(a->address), "%s", addr);
    }
    if (resp) dbus_message_unref(resp);
    dbus_connection_unref(session);
    if (dbus_error_is_set(&err)) dbus_error_free(&err);
    if (!a->address[0]) {
        pthread_mutex_destroy(&a->mu);
        free(a);
        errno = ENOSYS;
        return NULL;
    }
    DBusConnection *bus = dbus_connection_open_private(a->address, &err);
    if (!bus || dbus_error_is_set(&err) || !dbus_bus_register(bus, &err)) {
        if (dbus_error_is_set(&err)) dbus_error_free(&err);
        if (bus) { dbus_connection_close(bus); dbus_connection_unref(bus); }
        pthread_mutex_destroy(&a->mu);
        free(a);
        errno = ENOSYS;
        return NULL;
    }
    dbus_connection_set_exit_on_disconnect(bus, FALSE);
    const char *unique = dbus_bus_get_unique_name(bus);
    if (!unique) unique = "";
    snprintf(a->bus_name, sizeof(a->bus_name), "%s", unique);
    a->bus = bus;
    if (!dbus_connection_register_object_path(bus, A11Y_ROOT_PATH, &g_a11y_vtable, a) ||
        !dbus_connection_register_fallback(bus, A11Y_NODE_PREFIX, &g_a11y_vtable, a)) {
        dbus_connection_close(bus);
        dbus_connection_unref(bus);
        pthread_mutex_destroy(&a->mu);
        free(a);
        errno = ENOMEM;
        return NULL;
    }
    // Embed our root into the AT-SPI registry. Registry activation on the accessibility bus
    // creates org.a11y.atspi.Registry on demand; failure leaves the adapter usable if the registry
    // starts later, so it is not fatal.
    DBusMessage *embed = dbus_message_new_method_call("org.a11y.atspi.Registry", A11Y_ROOT_PATH,
                                                       "org.a11y.atspi.Socket", "Embed");
    if (embed) {
        DBusMessageIter it, st;
        dbus_message_iter_init_append(embed, &it);
        dbus_message_iter_open_container(&it, DBUS_TYPE_STRUCT, NULL, &st);
        const char *me = a->bus_name;
        dbus_message_iter_append_basic(&st, DBUS_TYPE_STRING, &me);
        const char *root = A11Y_ROOT_PATH;
        dbus_message_iter_append_basic(&st, DBUS_TYPE_OBJECT_PATH, &root);
        dbus_message_iter_close_container(&it, &st);
        DBusError eerr;
        dbus_error_init(&eerr);
        DBusMessage *er = dbus_connection_send_with_reply_and_block(bus, embed, 2000, &eerr);
        if (er) dbus_message_unref(er);
        if (dbus_error_is_set(&eerr)) dbus_error_free(&eerr);
        dbus_message_unref(embed);
    }
    if (pthread_create(&a->thread, NULL, a11y_thread_main, a) != 0) {
        dbus_connection_close(bus);
        dbus_connection_unref(bus);
        pthread_mutex_destroy(&a->mu);
        free(a);
        errno = ENOMEM;
        return NULL;
    }
    a->thread_started = true;
    return a;
}

void ui_linux_a11y_set_action_callback(UiLinuxA11y *a, void (*cb)(uint64_t, void *), void *ctx) {
    if (!a) return;
    pthread_mutex_lock(&a->mu);
    a->action_cb = cb;
    a->action_ctx = ctx;
    pthread_mutex_unlock(&a->mu);
}

bool ui_linux_a11y_update(
    UiLinuxA11y *a,
    const UiA11yNode *nodes, uint64_t node_count,
    const uint64_t *removed, uint64_t removed_count,
    const uint8_t *text_bytes, uint64_t text_len,
    uint64_t focus_id, bool focus_changed
) {
    if (!a || !a->bus) { errno = ENOSYS; return false; }
    if (node_count > 0 && !nodes) return false;
    if (removed_count > 0 && !removed) return false;
    pthread_mutex_lock(&a->mu);
    char path[96];
    for (uint64_t i = 0; i < removed_count; i++) {
        int32_t ix = find_entry(a, removed[i]);
        if (ix >= 0) {
            uint32_t u = (uint32_t)ix;
            format_node_path(path, sizeof(path), a->entries[u].node.id);
            (void)dbus_connection_unregister_object_path(a->bus, path);
            format_node_path(path, sizeof(path), a->entries[u].node.parent);
            free(a->entries[u].label);
            free(a->entries[u].value);
            a->entries[u] = a->entries[a->len - 1u];
            a->len--;
            (void)emit_atspi_signal(a, path, "ChildrenChanged", "remove", (int32_t)u, 0);
        }
        if (a->focus_id == removed[i]) a->focus_id = 0uLL;
    }
    for (uint64_t i = 0; i < node_count; i++) {
        const UiA11yNode *n = &nodes[i];
        if (n->id == 0uLL) continue;
        int32_t ix = find_entry(a, n->id);
        bool added = false;
        if (ix < 0) {
            if (a->len == a->cap) {
                if (a->cap > (uint32_t)INT32_MAX / 2u) { pthread_mutex_unlock(&a->mu); return false; }
                uint32_t next_cap = a->cap ? a->cap * 2u : 32u;
                UiLinuxA11yEntry *grown = realloc(a->entries, (size_t)next_cap * sizeof(UiLinuxA11yEntry));
                if (!grown) { pthread_mutex_unlock(&a->mu); return false; }
                a->entries = grown;
                a->cap = next_cap;
            }
            ix = (int32_t)a->len++;
            a->entries[ix] = (UiLinuxA11yEntry){ 0 };
            format_node_path(path, sizeof(path), n->id);
            (void)dbus_connection_register_object_path(a->bus, path, &g_a11y_vtable, a);
            added = true;
        }
        UiLinuxA11yEntry *e = &a->entries[ix];
        bool was_checked = !added && (e->node.flags & UI_A11Y_FLAG_CHECKED) != 0u;
        bool was_mixed = !added && !was_checked && e->value && strcmp(e->value, "mixed") == 0;
        bool is_checked = (n->flags & UI_A11Y_FLAG_CHECKED) != 0u;
        bool changed = added || e->node.role != n->role || e->node.flags != n->flags
                    || e->node.x != n->x || e->node.y != n->y || e->node.w != n->w || e->node.h != n->h;
        free(e->label);
        free(e->value);
        e->node = *n;
        e->label = dup_utf8_slice(text_bytes, text_len, n->label_at, n->label_len);
        e->value = dup_utf8_slice(text_bytes, text_len, n->value_at, n->value_len);
        bool is_mixed = !is_checked && e->value && strcmp(e->value, "mixed") == 0;
        if (added) {
            format_node_path(path, sizeof(path), n->parent);
            (void)emit_atspi_signal(a, path, "ChildrenChanged", "add", (int32_t)ix, 0);
        } else if (changed) {
            format_node_path(path, sizeof(path), n->id);
            (void)emit_atspi_signal(a, path, "PropertyChange", "accessible-name", 0, 0);
            (void)emit_atspi_signal(a, path, "BoundsChanged", "", 0, 0);
        }
        if (n->role == UI_A11Y_ROLE_SWITCH && (added || was_checked != is_checked)) {
            format_node_path(path, sizeof(path), n->id);
            (void)emit_atspi_signal(a, path, "StateChanged", "checked", is_checked ? 1 : 0, 0);
        }
        if (n->role == UI_A11Y_ROLE_SWITCH && (added ? is_mixed : was_mixed != is_mixed)) {
            format_node_path(path, sizeof(path), n->id);
            (void)emit_atspi_signal(a, path, "StateChanged", "indeterminate", is_mixed ? 1 : 0, 0);
        }
    }
    if (focus_changed && a->focus_id != focus_id) {
        if (a->focus_id != 0uLL) {
            format_node_path(path, sizeof(path), a->focus_id);
            (void)emit_atspi_signal(a, path, "StateChanged", "focused", 0, 0);
        }
        a->focus_id = focus_id;
        if (focus_id != 0uLL) {
            format_node_path(path, sizeof(path), focus_id);
            (void)emit_atspi_signal(a, path, "StateChanged", "focused", 1, 0);
        }
    }
    dbus_connection_flush(a->bus);
    pthread_mutex_unlock(&a->mu);
    return true;
}

bool ui_linux_a11y_announce(UiLinuxA11y *a, const uint8_t *text, uint64_t text_len, bool polite) {
    if (!a || !a->bus || !text || text_len == 0u) {
        if (!a || !a->bus) errno = ENOSYS;
        return false;
    }
    size_t max_len = text_len > 4096uLL ? 4096u : (size_t)text_len;
    const uint8_t *nul = memchr(text, 0, max_len);
    if (nul) max_len = (size_t)(nul - text);
    size_t clamped = ui_utf8_clamp(text, max_len, max_len);
    if (clamped == 0u) return false;
    char *msg = dup_utf8_slice(text, (uint64_t)clamped, 0u, (uint32_t)clamped);
    if (!msg) return false;
    pthread_mutex_lock(&a->mu);
    bool sent = emit_atspi_signal(a, A11Y_ROOT_PATH, "Announcement", msg, polite ? 1 : 2, 0);
    if (sent) dbus_connection_flush(a->bus);
    pthread_mutex_unlock(&a->mu);
    free(msg);
    return sent;
}

void ui_linux_a11y_destroy(UiLinuxA11y *a) {
    if (!a) return;
    if (a->thread_started) {
        atomic_store_explicit(&a->stop, true, memory_order_release);
        (void)pthread_join(a->thread, NULL);
    }
    pthread_mutex_lock(&a->mu);
    a->action_cb = NULL;
    a->action_ctx = NULL;
    for (uint32_t i = 0; i < a->len; i++) {
        free(a->entries[i].label);
        free(a->entries[i].value);
    }
    free(a->entries);
    a->entries = NULL;
    a->len = a->cap = 0u;
    pthread_mutex_unlock(&a->mu);
    if (a->bus) {
        dbus_connection_close(a->bus);
        dbus_connection_unref(a->bus);
        a->bus = NULL;
    }
    pthread_mutex_destroy(&a->mu);
    free(a);
}

#else
UiLinuxA11y *ui_linux_a11y_create(const char *title) {
    (void)title;
    errno = ENOSYS;
    return NULL;
}

void ui_linux_a11y_set_action_callback(UiLinuxA11y *a, void (*cb)(uint64_t, void *), void *ctx) {
    (void)a; (void)cb; (void)ctx;
}

bool ui_linux_a11y_update(
    UiLinuxA11y *a,
    const UiA11yNode *nodes, uint64_t node_count,
    const uint64_t *removed, uint64_t removed_count,
    const uint8_t *text_bytes, uint64_t text_len,
    uint64_t focus_id, bool focus_changed
) {
    (void)a; (void)nodes; (void)node_count; (void)removed; (void)removed_count;
    (void)text_bytes; (void)text_len; (void)focus_id; (void)focus_changed;
    errno = ENOSYS;
    return false;
}

bool ui_linux_a11y_announce(UiLinuxA11y *a, const uint8_t *text, uint64_t text_len, bool polite) {
    (void)a; (void)text; (void)text_len; (void)polite;
    errno = ENOSYS;
    return false;
}

void ui_linux_a11y_destroy(UiLinuxA11y *a) {
    (void)a;
}
#endif
