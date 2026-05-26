import math
import re
from collections import Counter
import random


class OneHotEncoder:
    def __init__(self, max_categories=10):
        self.vocab = {}
        self.feature_names = []
        self.max_categories=max_categories

    def fit(self, values):
        counter = Counter(values)
        most_common = [val for val, _ in counter.most_common(self.max_categories - 1)]
        self.feature_names = most_common
        self.vocab = {word: ind for ind, word in enumerate(self.feature_names)}

    def transform_one(self, value):
        vector = [0] * len(self.vocab)

        if value in self.vocab:
            vector[self.vocab[value]] = 1
        return vector

    def transform(self, values):
        return [self.transform_one(value) for value in values]

class TextVectorizer:
    def __init__(self, max_features=100, min_word_freq=5):
        self.max_features = max_features
        self.min_word_freq = min_word_freq
        self.vocab = {}
        self.feature_names = []

    def tokenize(self, text):
        text = text.lower()
        words = re.findall(r"[a-zA-Zа-яА-Я0-9]+", text)
        return words

    def fit(self, texts):
        counter = Counter()
        for text in texts:
            words = set(self.tokenize(text))
            counter.update(words)

        filtered_words = []
        for word, freq in counter.items():
            if freq >= self.min_word_freq:
                filtered_words.append((word, freq))

        filtered_words.sort(key=lambda x: x[1], reverse=True)
        filtered_words = filtered_words[:self.max_features]

        self.feature_names = [word for word, _ in filtered_words]
        self.vocab = {word: ind for ind, word in enumerate(self.feature_names)}

    def transform_one(self, text):
        vector = [0] * len(self.vocab)
        words = set(self.tokenize(text))

        for word in words:
            if word in self.vocab:
                vector[self.vocab[word]] = 1
        return vector

    def transform(self, texts):
        return [self.transform_one(text) for text in texts]


class DecisionTreeRegressor:
    def __init__(self, max_depth=18, min_samples_split=3, min_samples_leaf=1):
        self.max_depth = max_depth
        self.min_samples_split = min_samples_split
        self.min_samples_leaf = min_samples_leaf
        self.tree = None

    def fit(self, X, y):
        random.seed(42)
        self.tree = self._build_tree(list(zip(X, y)), depth=0)

    def _build_tree(self, data, depth):
        if len(data) < self.min_samples_split or depth >= self.max_depth:
            return {"leaf": True, "value": sum(d[1] for d in data) / len(data) if data else 0}

        best_mse = float('inf')
        best_split = None
        best_left = best_right = None

        n_features = len(data[0][0])
        features_to_check = random.sample(range(n_features), max(5, int(n_features * 0.8)))

        for f in features_to_check:
            unique_vals = sorted({row[0][f] for row in data})
            if len(unique_vals) < 2:
                continue

            step = max(1, len(unique_vals) // 20)
            for i in range(0, len(unique_vals)-1, step):
                threshold = (unique_vals[i] + unique_vals[i+1]) / 2

                left = [row for row in data if row[0][f] <= threshold]
                right = [row for row in data if row[0][f] > threshold]

                if len(left) < self.min_samples_leaf or len(right) < self.min_samples_leaf:
                    continue

                mse = self._mse_split(left, right)
                if mse < best_mse:
                    best_mse = mse
                    best_split = (f, threshold)
                    best_left = left
                    best_right = right

        if best_split is None:
            return {"leaf": True, "value": sum(d[1] for d in data) / len(data) if data else 0}

        return {
            "leaf": False,
            "feature": best_split[0],
            "threshold": best_split[1],
            "left": self._build_tree(best_left, depth + 1),
            "right": self._build_tree(best_right, depth + 1)
        }

    def _mse_split(self, left, right):
        if not left or not right:
            return float('inf')
        ml = sum(d[1] for d in left) / len(left)
        mr = sum(d[1] for d in right) / len(right)
        return (sum((d[1]-ml)**2 for d in left) + sum((d[1]-mr)**2 for d in right)) / (len(left) + len(right))

    def predict_one(self, x):
        node = self.tree
        while not node["leaf"]:
            if x[node["feature"]] <= node["threshold"]:
                node = node["left"]
            else:
                node = node["right"]
        return node["value"]

    def predict(self, X):
        return [self.predict_one(x) for x in X]


def train_test_split(data, train_ratio=0.70):
    import random
    random.shuffle(data)
    split_index = int(len(data) * train_ratio)
    train_data = data[:split_index]
    test_data = data[split_index:]
    return train_data, test_data


def calculate_rmse(y_true, y_pred):
    total = 0.0
    for yt, yp in zip(y_true, y_pred):
        total += (yt - yp) ** 2
    mse = total / len(y_true)
    return math.sqrt(mse)

def calculate_mae(y_true, y_pred):
    total = 0.0
    for yt, yp in zip(y_true, y_pred):
        total += abs(yt - yp)
    return total / len(y_true)


def calculate_r2(y_true, y_pred):
    mean_true = sum(y_true) / len(y_true)
    ss_total = sum((yt - mean_true) ** 2 for yt in y_true)
    ss_residual = sum((yt - yp) ** 2 for yt, yp in zip(y_true, y_pred))
    return 1 - (ss_residual / ss_total) if ss_total != 0 else 0

def load_data_from_db():
    from PostgreSQLDatabase import PostgreSQLDatabase

    query = """
        SELECT 
        name,
        city,
        schedule,
        experience,
        CASE
            WHEN salary_top IS NOT NULL
                THEN ((salary_bottom::int + salary_top::int) / 2)::int
            ELSE salary_bottom::int
        END AS target_salary
        FROM vacancies
        WHERE name IS NOT NULL 
        AND currency = 'RUR'
        AND salary_bottom IS NOT NULL
        AND city IS NOT NULL
        AND schedule IS NOT NULL
        AND experience IS NOT NULL
        AND (
        CASE
            WHEN salary_top IS NOT NULL
                THEN ((salary_bottom::int + salary_top::int) / 2)::int
            ELSE salary_bottom::int
        END
        ) BETWEEN 30000 AND 300000
    """
    with PostgreSQLDatabase() as cursor:
        cursor.execute(query)
        rows = cursor.fetchall()
    return rows


def build_matrix(data, name_vectorizer, city_encoder, schedule_encoder, experience_encoder):
    X = []
    for el in data:
        name = el[0]
        city = el[1]
        schedule = el[2]
        experience = el[3]

        x = [*name_vectorizer.transform_one(name),
             *city_encoder.transform_one(city),
             *schedule_encoder.transform_one(schedule),
             *experience_encoder.transform_one(experience)]
        X.append(x)
    return X


if __name__ == "__main__":
    data = load_data_from_db()
    train_data, test_data = train_test_split(data)
    train_names = [el[0] for el in train_data]
    train_cities = [el[1] for el in train_data]
    train_schedules = [el[2] for el in train_data]
    train_experiences = [el[3] for el in train_data]
    train_y = [el[4] for el in train_data]

    test_y = [el[4] for el in test_data]

    name_vectorizer = TextVectorizer(max_features=400, min_word_freq=20)

    city_encoder = OneHotEncoder(max_categories=200)
    schedule_encoder = OneHotEncoder()
    experience_encoder = OneHotEncoder()

    name_vectorizer.fit(train_names)

    city_encoder.fit(train_cities)
    schedule_encoder.fit(train_schedules)
    experience_encoder.fit(train_experiences)

    train_X = build_matrix(train_data, name_vectorizer, city_encoder, schedule_encoder, experience_encoder)
    test_X = build_matrix(test_data, name_vectorizer, city_encoder, schedule_encoder, experience_encoder)

    model = DecisionTreeRegressor(
        max_depth=25,
        min_samples_split=3,
        min_samples_leaf=1
    )

    model.fit(train_X, train_y)

    train_pred = model.predict(train_X)
    test_pred = model.predict(test_X)

    print(
        f"Обучающая выборка: RMSE={calculate_rmse(train_y, train_pred):.2f}, "
        f"MAE={calculate_mae(train_y, train_pred):.2f}, R^2={calculate_r2(train_y, train_pred):.4f}")
    print(
        f"Тестовая выборка:  RMSE={calculate_rmse(test_y, test_pred):.2f}, "
        f"MAE={calculate_mae(test_y, test_pred):.2f}, "
        f"R^2={calculate_r2(test_y, test_pred):.4f}")
    print("Введите название IT-направления. Выход - 'exit'")
    while True:
        print("Название вакансии")
        name = input().strip()

        if name.lower() == 'exit':
            break

        print("Город")
        city = input().strip()

        print("График (полный день, удалённый, сменный, гибкий, вахта)")
        schedule = input().strip()

        print("Опыт работы (Нет опыта, От 1 года до 3 лет, От 3 до 6 лет, Более 6 лет)")
        experience = input().strip()
        x = [*name_vectorizer.transform_one(name),
             *city_encoder.transform_one(city),
             *schedule_encoder.transform_one(schedule),
             *experience_encoder.transform_one(experience)
        ]
        prediction = model.predict_one(x)

        print(f"Примерная зарплата на данное направление: {prediction:.2f}")