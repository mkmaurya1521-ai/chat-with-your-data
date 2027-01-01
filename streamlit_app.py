import sqlite3, random
import pandas as pd
import streamlit as st
from transformers import pipeline

st.set_page_config(page_title="Chat with Your Data")
st.title("Chat with Your Data")
st.write("Type a question in plain English. The AI writes SQL and runs it on a sample sales database.")

# ---------- Database ----------
@st.cache_resource
def get_connection():
    random.seed(1)
    regions = ["North", "South", "East", "West"]
    products = {"Laptop": 55000, "Phone": 20000, "Headphones": 3000, "Tablet": 25000}
    rows = []
    for i in range(1, 201):
        product = random.choice(list(products))
        rows.append({
            "id": i,
            "order_date": f"2025-{random.randint(1,12):02d}-{random.randint(1,28):02d}",
            "region": random.choice(regions),
            "product": product,
            "quantity": random.randint(1, 5),
            "price": products[product],
        })
    conn = sqlite3.connect(":memory:", check_same_thread=False)
    pd.DataFrame(rows).to_sql("sales", conn, index=False)
    conn.execute("PRAGMA query_only = ON")
    return conn

conn = get_connection()

def run_sql(sql):
    sql = sql.strip().rstrip(";")
    if not sql.lower().startswith(("select", "with")) or ";" in sql:
        return None, "Blocked: only a single SELECT query is allowed."
    try:
        return pd.read_sql(sql, conn), None
    except Exception as e:
        return None, f"SQL error: {e}"

# ---------- Model ----------
@st.cache_resource
def load_model():
    return pipeline("text-generation", model="Qwen/Qwen2.5-Coder-0.5B-Instruct")

schema = """Table: sales
Columns: id, order_date (text, format YYYY-MM-DD), region (North/South/East/West),
product (Laptop/Phone/Headphones/Tablet), quantity (int), price (int, per unit).
Total sales amount = quantity * price."""

example = """Example question: Which product sold the most units in each region?
Example SQL:
WITH t AS (
  SELECT region, product, SUM(quantity) AS units
  FROM sales GROUP BY region, product
), r AS (
  SELECT *, RANK() OVER (PARTITION BY region ORDER BY units DESC) AS rnk FROM t
)
SELECT region, product, units FROM r WHERE rnk = 1"""

system_msg = f"""You write SQLite queries. Use only this schema:
{schema}

Rules:
- Always include the grouping column (like region) in SELECT.
- Never select a column that is not in GROUP BY or inside an aggregate.
- 'Best seller' means highest total sales amount (quantity * price), unless the user says units.
- For 'top item per group', use a window function like the example.
- Return ONLY the SQL, no explanation, no markdown.

{example}"""

def ai_write_sql(question):
    llm = load_model()
    messages = [
        {"role": "system", "content": system_msg},
        {"role": "user", "content": question},
    ]
    out = llm(messages, max_new_tokens=250, do_sample=False)
    sql = out[0]["generated_text"][-1]["content"]
    return sql.replace("```sql", "").replace("```", "").strip()

# ---------- Screen ----------
tab1, tab2 = st.tabs(["Ask in English", "Write SQL"])

with tab1:
    question = st.text_input("Ask a question about the sales data",
                             placeholder="Which region has the highest total sales?")
    if st.button("Ask") and question:
        with st.spinner("AI is writing the SQL... (first time can take a minute)"):
            sql = ai_write_sql(question)
        st.subheader("SQL written by AI")
        st.code(sql, language="sql")
        result, error = run_sql(sql)
        if error:
            st.error(error)
        else:
            st.dataframe(result)

with tab2:
    default_sql = "SELECT region, SUM(quantity * price) AS total_sales\nFROM sales\nGROUP BY region\nORDER BY total_sales DESC"
    my_sql = st.text_area("Write your own SQL (table name: sales)", value=default_sql, height=150)
    if st.button("Run SQL"):
        result, error = run_sql(my_sql)
        if error:
            st.error(error)
        else:
            st.dataframe(result)
