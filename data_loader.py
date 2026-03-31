"""
data_loader.py
Reusable data loading module — imported in Weeks 5 through 12.
Push this to your GitHub repo now.
"""
import sqlite3
import pandas as pd

DB = 'ai_dataset.db'

def load_reviews(sentiment=None, min_rating=0.0, limit=None):
    """Load movie reviews with optional filters."""
    conn = sqlite3.connect(DB)
    where = 'WHERE rating >= ?'
    params = [min_rating]
    if sentiment:
        where += ' AND sentiment = ?'
        params.append(sentiment)
    lim = f'LIMIT {limit}' if limit else ''
    df = pd.read_sql_query(
        f'SELECT * FROM movie_reviews {where} ORDER BY id {lim}',
        conn, params=params
    )
    conn.close()
    return df

def load_errors():
    """Load all misclassified predictions with user info."""
    conn = sqlite3.connect(DB)
    df = pd.read_sql_query('''
        SELECT u.username, p.review_text,
               p.predicted_label, p.actual_label, p.confidence
        FROM users u
        INNER JOIN model_predictions p ON u.user_id = p.user_id
        WHERE p.predicted_label != p.actual_label
    ''', conn)
    conn.close()
    return df

def get_accuracy():
    """Return overall model accuracy as a float 0-100."""
    conn = sqlite3.connect(DB)
    c = conn.cursor()
    c.execute('''
        SELECT ROUND(100.0 *
            SUM(CASE WHEN predicted_label = actual_label THEN 1 ELSE 0 END)
            / COUNT(*), 1)
        FROM model_predictions
    ''')
    acc = c.fetchone()[0]
    conn.close()
    return acc

# ── Test it ──────────────────────────────────────────────
if __name__ == '__main__':
    df = load_reviews()
    print(f'All reviews: {len(df)}')

    df_pos = load_reviews(sentiment='positive', min_rating=8.0)
    print(f'Positive + rating>=8: {len(df_pos)}')

    errors = load_errors()
    print(f'Model errors: {len(errors)}')

    acc = get_accuracy()
    print(f'Model accuracy: {acc}%')