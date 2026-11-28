import numpy as np

def gradient_descent(x, y, lr, n_epochs, w0=0.0, b0=0.0):
    w, b = w0, b0
    n = len(x)
    
    # Истории начинаются со стартовых значений
    w_history = [w]
    b_history = [b]
    losses = []
    
    for epoch in range(n_epochs):
        # 1. Предсказание
        y_pred = b + w * x
        
        # 2. Ошибка
        error = y_pred - y
        
        # 3. Градиенты
        dw = (2 / n) * np.sum(error * x)
        db = (2 / n) * np.sum(error)
        
        # 4. Обновление параметров (ОДНОВРЕМЕННО, используя старые w и b)
        w = w - lr * dw
        b = b - lr * db
        
        # Проверка на бесконечность или NaN (защита от слишком большого lr)
        if not np.isfinite(w) or not np.isfinite(b):
            raise FloatingPointError("Уменьшите lr")
            
        # 5. Запись в историю
        w_history.append(w)
        b_history.append(b)
        
        # Считаем MSE после обновления и добавляем в список потерь
        current_mse = np.mean((y - (b + w * x)) ** 2)
        losses.append(current_mse)
        
    return w, b, losses, w_history, b_history