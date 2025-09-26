#Arthur Leonel Paganella
#pêndulo
import cv2
import numpy as np
import matplotlib.pyplot as plt
from scipy.optimize import curve_fit


# Função do oscilador harmônico
def damped_oscillator(t, A, b, w, phi):
    return A * np.exp(-b * t) * np.cos(w * t - phi)


def find_pendulum_position(frame):
    # Converte para o espaço de cor HSV
    hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)

    # Define os limites de cor para a bola verde
    lower_green = np.array([35, 100, 100])
    upper_green = np.array([85, 255, 255])

    # Cria uma máscara para a cor verde
    mask = cv2.inRange(hsv, lower_green, upper_green)

    # Aplica operações morfológicas para refinar a máscara
    mask = cv2.erode(mask, None, iterations=2)
    mask = cv2.dilate(mask, None, iterations=2)

    # Encontra os contornos na máscara
    contours, _ = cv2.findContours(mask.copy(), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    # Inicializa a posição do centro
    center = None

    if len(contours) > 0:
        # Encontra o maior contorno (a bola)
        c = max(contours, key=cv2.contourArea)

        # Filtra o contorno por área para evitar pequenos ruídos
        if cv2.contourArea(c) > 50:
            # Encontra o círculo que melhor se encaixa no contorno
            ((x, y), radius) = cv2.minEnclosingCircle(c)
            center = (int(x), int(y))

            # Filtra por raio
            if radius > 5:
                return center

    return None


def main(video_path):
    cap = cv2.VideoCapture(video_path)  # Inicializa a leitura do vídeo a partir do caminho do arquivo.

    positions_x = []  # Lista para armazenar a coordenada X do pêndulo em cada frame.
    times = []  # Lista para armazenar o tempo correspondente a cada posição.
    start_time = None  # Variável para marcar o tempo de início do vídeo, permitindo que o tempo seja relativo.

    # Define a largura desejada para a janela de visualização.
    new_width = 800

    while cap.isOpened():  # Inicia um loop que continua enquanto o vídeo estiver aberto.
        ret, frame = cap.read()  # Lê o próximo frame do vídeo. 'ret' é True se a leitura for bem-sucedida.
        if not ret:
            break  # Sai do loop se não houver mais frames.

        # Redimensiona o frame para a nova largura, mantendo a proporção para evitar distorção.
        height, width, _ = frame.shape
        new_height = int(new_width * height / width)
        resized_frame = cv2.resize(frame, (new_width, new_height))

        if start_time is None:
            # Captura o tempo do primeiro frame para servir como referência (tempo zero).
            start_time = cap.get(cv2.CAP_PROP_POS_MSEC) / 1000.0

        # Chama a função para encontrar a posição do pêndulo no frame redimensionado.
        position = find_pendulum_position(resized_frame)

        if position:  # Se uma posição válida for detectada...
            x, y = position
            positions_x.append(x)  # Adiciona a posição X à lista de dados.
            current_time = cap.get(cv2.CAP_PROP_POS_MSEC) / 1000.0
            times.append(current_time - start_time)  # Adiciona o tempo relativo à lista de dados.

            # Desenha um círculo verde na posição detectada para visualização.
            cv2.circle(resized_frame, position, 10, (0, 255, 0), 2)

            # Exibe o frame redimensionado com o círculo na janela 'Pendulo'.
        cv2.imshow('Pendulo', resized_frame)

        if cv2.waitKey(1) & 0xFF == ord('q'):
            break  # Sai do loop se a tecla 'q' for pressionada.

    cap.release()  # Libera o objeto de captura de vídeo.
    cv2.destroyAllWindows()  # Fecha todas as janelas do OpenCV.

    if not positions_x:
        # Se nenhuma posição foi detectada, o programa para aqui.
        print("Nenhuma posição do pêndulo foi detectada.")
        return

    try:
        # -------------------------------------------------------------
        # Esta seção do código é onde a mágica da física acontece.
        # Os dados coletados (times e positions_x) são usados para
        # encontrar a curva que melhor os descreve.
        # -------------------------------------------------------------

        # Parâmetros iniciais para a função de ajuste da curva (curve_fit).
        initial_params = [max(positions_x) - np.mean(positions_x), 0.1, 2 * np.pi / 1.5, 0]
        # Ajusta a curva do oscilador amortecido aos dados coletados para encontrar A, b, w e phi.
        params, cov = curve_fit(damped_oscillator, times, positions_x, p0=initial_params)
        A_fit, b_fit, w_fit, phi_fit = params  # Atribui os parâmetros ajustados.

        # Calcula o fator de qualidade (Q) a partir dos parâmetros encontrados.
        Q = w_fit / (2 * b_fit)

        # Imprime os resultados no console.
        print(f"Parâmetros encontrados:")
        print(f"A = {A_fit:.4f}")
        print(f"b = {b_fit:.4f}")
        print(f"w = {w_fit:.4f}")
        print(f"phi = {phi_fit:.4f}")
        print(f"Fator de Qualidade (Q) = {Q:.4f}")

        # Plota o gráfico dos dados e da curva ajustada.
        plt.figure(figsize=(10, 6))
        plt.plot(times, positions_x, 'o', label='Dados do Vídeo')
        t_plot = np.linspace(min(times), max(times), 500)
        plt.plot(t_plot, damped_oscillator(t_plot, A_fit, b_fit, w_fit, phi_fit), label='Ajuste da Curva')
        plt.title('Movimento do Pêndulo Amortecido')
        plt.xlabel('Tempo (s)')
        plt.ylabel('Posição X (px)')
        plt.legend()
        plt.grid(True)
        plt.show()  # Exibe o gráfico.

    except RuntimeError as e:
        # Se o ajuste da curva falhar (por dados insuficientes ou ruído excessivo), um erro é impresso.
        print(f"Erro no ajuste da curva: {e}")
        print(
            "Verifique se o movimento capturado é um oscilador harmônico amortecido e ajuste os parâmetros iniciais (p0).")

if __name__ == '__main__':
    video_path = 'VID_20250925_200819870.mp4'
    main(video_path)
