import streamlit as st


def render_header():

    st.markdown(
        """
<div class="chat-header">

<div class="title">
🤖 PDF Assistant
</div>

<div class="online">
🟢 Online
</div>

</div>
""",
        unsafe_allow_html=True
    )


def render_user_message(message):

    st.markdown(
        f"""
<div class="user-container">

<div class="user-msg">

{message}

</div>

</div>
""",
        unsafe_allow_html=True
    )


def render_bot_message(message):

    st.markdown(
        f"""
<div class="bot-wrapper">

<div class="bot-name">
🤖 PDF Assistant
</div>

<div class="bot-msg">

{message}

</div>

</div>
""",
        unsafe_allow_html=True
    )


def render_chat_history(messages):

    for msg in messages:

        if msg["role"] == "user":

            render_user_message(
                msg["content"]
            )

        else:

            render_bot_message(
                msg["content"]
            )


def render_sources(source_docs):

    with st.expander("📄 Source Chunks"):

        for i, doc in enumerate(source_docs):

            st.markdown(
                f"### Source {i+1}"
            )

            st.markdown(
                f"""
<div class="source-box">

{doc.page_content}

</div>
""",
                unsafe_allow_html=True
            )

            st.write("")

def render_typing():

    st.markdown(
        """
<div class="bot-wrapper">

<div class="bot-name">
🤖 PDF Assistant
</div>

<div class="bot-msg">

<span>Typing...</span>

</div>

</div>
""",
        unsafe_allow_html=True
    )