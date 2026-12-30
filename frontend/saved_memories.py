import streamlit as st

from backend import memory
from frontend.async_bridge import run_async


def apply_memory_action(operation, *args):
    try:
        run_async(operation(*args))
    except (memory.MemoryItemUnavailable, memory.InvalidMemoryAction) as exc:
        st.warning(str(exc))
    except Exception:
        st.error("Could not update saved memories. Try again.")
    else:
        st.rerun()


def show_facts(facts):
    if not facts:
        st.caption("No saved facts yet.")
        return

    for fact in facts:
        fact_id = fact["id"]
        st.text(fact["fact"])
        with st.popover("Fact actions", key=f"fact_actions_{fact_id}"):
            if st.button("Stop using this fact", key=f"stop_fact_{fact_id}"):
                apply_memory_action(memory.stop_using_fact, fact_id)

            confirmed = st.checkbox("Permanently delete this fact", key=f"confirm_fact_{fact_id}")
            if st.button("Delete fact", key=f"delete_fact_{fact_id}", disabled=not confirmed):
                apply_memory_action(memory.delete_fact, fact_id)


def show_entities(entities):
    if not entities:
        st.caption("No saved entities yet.")
        return

    for entity in entities:
        entity_id = entity["id"]
        st.text(f"{entity['name']} ({entity['type']})")
        if not entity["can_forget"]:
            st.caption("Your account entity is protected.")
            continue
        with st.popover("Entity actions", key=f"entity_actions_{entity_id}"):
            with st.form(f"rename_entity_{entity_id}"):
                name = st.text_input("Entity name", value=entity["name"])
                if st.form_submit_button("Rename entity"):
                    apply_memory_action(memory.rename_saved_entity, entity_id, name)

            confirmed = st.checkbox("Remove this entity and its connected facts", key=f"confirm_entity_{entity_id}")
            if st.button("Forget entity", key=f"forget_entity_{entity_id}", disabled=not confirmed):
                apply_memory_action(memory.forget_saved_entity, entity_id)


def show_saved_memories():
    if not memory.MEMORY_ENABLED:
        return
    with st.sidebar.expander("Saved memories"):
        if not st.toggle("View saved memories"):
            return
        view = st.radio("Memory view", ("Facts", "Entities"), horizontal=True, label_visibility="collapsed")
        try:
            items = run_async(memory.list_saved_facts() if view == "Facts" else memory.list_saved_entities())
        except Exception:
            st.warning("Saved memories are temporarily unavailable.")
            return

        if view == "Facts":
            show_facts(items)
        else:
            show_entities(items)
