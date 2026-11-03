#"""Единая функция расчёта метрик — используется всеми последующими практиками."""
from sklearn.metrics import accuracy_score, f1_score
 
 
def evaluate(y_true, y_pred) -> dict:
    #"""Возвращает {'accuracy': ..., 'macro_f1': ...}. Одна точка расчёта на весь семестр."""
    # допишите тело: посчитайте accuracy и macro-F1 и верните словарь с этими двумя ключами
     
    acc = accuracy_score(y_true, y_pred)
    f1 = f1_score(y_true, y_pred, average="macro")
    
    dictionary = {
        'accuracy': acc,
        'macro_f1': f1
    }
    return dictionary