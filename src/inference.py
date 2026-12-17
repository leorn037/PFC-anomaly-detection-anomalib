import torch # Importar torch para converter imagens para tensor
import torchvision.transforms.v2 as v2 # Importar transforms para pré-processar imagens
from PIL import Image
import numpy as np
import time
from utils import Colors
import cv2
from anomalib.deploy import OpenVINOInferencer
from cabo_tracker import CaboTracker

ANOMALY_SCORE = 1.0

def predict_image(model, image, transform, image_size):
    """
    Executa a inferência adaptando automaticamente a entrada e a saída 
    dependendo se o modelo é OpenVINO ou PyTorch.
    """
    if isinstance(model, OpenVINOInferencer):
        # --- LÓGICA OPENVINO ---
        # OpenVINO espera Numpy Array (Cru). Se vier PIL, converte:
        image_numpy = np.array(image) if isinstance(image, Image.Image) else image

        # O OpenVINO faz o resize/normalize internamente usando o metadata.json
        predictions = model.predict(image=image_numpy)
        
        # Extração do score (com proteção caso já seja um float nativo do Python)
        score_val = predictions.pred_score
        pred_score = score_val.item() if hasattr(score_val, 'item') else float(score_val)
        
        
        # Mapa de Calor (Heat Map)
        if predictions.anomaly_map is not None:
            anomaly_map = np.squeeze(predictions.anomaly_map)
        else:
            anomaly_map = np.zeros((image_size, image_size), dtype=np.float32)

        # Máscara de Segmentação
        if predictions.pred_mask is not None:
            pred_mask = np.squeeze((predictions.pred_mask.astype(np.uint8) * 255))
        else:
            pred_mask = np.zeros((image_size, image_size), dtype=np.uint8)
    else:
        input_tensor = transform(image).unsqueeze(0) # Adiciona dimensão de batch
        with torch.no_grad():
            predictions = model.forward(input_tensor.to(model.device))

        # pred_score é um tensor (1,)
        pred_score = predictions.pred_score.cpu().item()

        try:
            # Se o modelo retornar um mapa de anomalia, use-o
            anomaly_map = predictions.anomaly_map.cpu().squeeze().numpy()
        except AttributeError:
            # Se o modelo NÃO retornar, crie um mapa preto (array de zeros)
            anomaly_map = np.zeros((image_size, image_size), dtype=np.float32)
            
        # 3. Extrair ou criar placeholder para a máscara de anomalia
        try:
            # Se o modelo retornar uma máscara, use-a
            pred_mask = predictions.pred_mask.cpu().squeeze().numpy().astype(np.uint8) * 255
        except AttributeError:
            # Se o modelo NÃO retornar, crie uma máscara preta (array de zeros)
            pred_mask = np.zeros((image_size, image_size), dtype=np.uint8)

    return image, anomaly_map, pred_score, pred_mask

def apply_pred_mask_on_image(image, pred_mask, color=(0,0,255)):

# O parâmetro alpha ajusta a transparência da máscara sobre a imagem.
# Para destacar ainda mais as bordas, use outline=True e, opcionalmente, altere a espessura do contorno.
# Adapte para coloração diferente conforme a classe de anomalia (se for o caso).

    # Converte imagem para RGB se estiver em formato PIL ou BGR
    if isinstance(image, np.ndarray):
        img = image.copy()
    else:  # Se for PIL, converte para np.ndarray
        img = np.array(image)
        if img.shape[2] == 4:  # Remove canal alpha se existir
            img = img[:, :, :3]

    # Redimensione a máscara para o tamanho da imagem
    pred_mask_resized = cv2.resize(pred_mask, (img.shape[1], img.shape[0]), interpolation=cv2.INTER_NEAREST)

    # Se quiser borda, desenhe contorno em volta de regiões anômalas:
    contours, _ = cv2.findContours(pred_mask_resized, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    cv2.drawContours(img, contours, -1, color, 1)

    return img

def live_inference_rasp(model, config, camera):
    """
    Realiza inferência em tempo real usando a Raspberry.

    Args:
        model (torch.nn.Module): O modelo Anomalib carregado para inferência.
        image_size (int): O tamanho para redimensionar a imagem de entrada do modelo.
        device (str): O dispositivo para onde enviar o modelo e os tensores ('cuda' ou 'cpu').
    """
    import os

    # 1. Configuração da Câmera
    picam2 = camera # Cria uma instância do controle da câmera
    image_size = config["image_size"]
    # Configuração de pré-visualização com resolução de 640x480 pixels
    config2 = picam2.create_preview_configuration(main={"size": (image_size, image_size), "format": "BGR888"})
    picam2.configure(config2)

    # Inicia a câmera e espera ficar estabilizada
    picam2.start()

    # 2. Pré-processamento: As mesmas transformações usadas no treinamento/inferência do dataset
    transform_for_model = v2.Compose([
        v2.Resize((image_size, image_size)),
        v2.ToTensor(),
    ])

    model.eval() # Coloca o modelo em modo de avaliação

    # 3. Configuração do Socket para Envio
    
    if config["websocket"]:
        import socket
        import pickle
        # --- Configurações UDP ---
        UDP_IP = config["pc_ip"] # IP do SEU PC (cliente)! A Raspberry Pi vai enviar para este IP.
        UDP_PORT = 5005        # Porta para onde a Pi vai ENVIAR os dados.
        # Nota: O IP do servidor da Pi é '0.0.0.0' para escutar, mas o cliente precisa do IP real da Pi.
        # Aqui, a Pi é o REMETENTE UDP, então precisa do IP do DESTINATÁRIO (seu PC).

        sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM) 

        print(f"{Colors.CYAN}Iniciando servidor UDP na Raspberry Pi. Enviando para {UDP_IP}:{UDP_PORT}{Colors.RESET}")
        print(f"{Colors.GREEN}Iniciando inferência em tempo real na Raspberry. Pressione 'q' para sair.{Colors.RESET}")

    try:
        while True:
            # Captura um frame da câmera como um array
            frame = picam2.capture_array()

            # Clona o frame original para exibir ao lado do mapa de anomalia
            original_frame_display = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            
            # Converter o frame OpenCV (BGR) para PIL RGB para o modelo
            frame_rgb_pil = Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))

            start_time=time.time()
            original_img, anomaly_map, pred_score, pred_mask = predict_image(model, frame_rgb_pil, transform_for_model, image_size)
            print(f"Tempo: {time.time()-start_time:.4f}, {pred_score:4f} / Score: {check_for_anomaly_by_score(pred_score, 0.9)} / Area: {check_for_anomaly_by_area(pred_mask, 100, 0.9)}")
            
            original_frame_display = apply_pred_mask_on_image(original_frame_display, pred_mask, color=(0,0,255))

            # Pós-processamento para visualização com OpenCV:
            # Redimensiona o mapa de anomalia para o tamanho do frame original
            # Normaliza o mapa de 0-1 para 0-255 (necessário para cv2.applyColorMap)
            anomaly_map_normalized = (anomaly_map * 255).astype(np.uint8)
            anomaly_map_resized = cv2.resize(anomaly_map_normalized, 
                                             (frame.shape[1], frame.shape[0]), # (largura, altura)
                                             interpolation=cv2.INTER_LINEAR)
            
            # Aplica um mapa de cores (heatmap) para melhor visualização
            anomaly_map_colored = cv2.applyColorMap(anomaly_map_resized, cv2.COLORMAP_JET)
                        
            if config["websocket"]:
                # Prepara os dados para envio: frame original, mapa colorido e score
                # Usaremos o frame original (BGR) do OpenCV e o mapa de anomalia colorido
                _, original_encoded = cv2.imencode('.jpg', frame, [int(cv2.IMWRITE_JPEG_QUALITY), 70]) # Qualidade 70 (0-100)
                # anomaly_map_colored é BGR
                _, anomaly_encoded = cv2.imencode('.jpg', anomaly_map_colored, [int(cv2.IMWRITE_JPEG_QUALITY), 70])

                data_to_send = {
                    'original_frame': original_encoded.tobytes(), # Envie bytes JPEG
                    'anomaly_map': anomaly_encoded.tobytes(),     # Envie bytes JPEG
                    'score': pred_score
                }

                # Serializa com pickle
                serialized = pickle.dumps(data_to_send)

                # Divide em pacotes menores se necessário
                for i in range(0, len(serialized), 65536):
                    sock.sendto(serialized[i:i+65536], (UDP_IP, UDP_PORT))

                time.sleep(0.1)
            else:
                # Adiciona o score na imagem original para display
                cv2.putText(original_frame_display, 
                            f"Score: {pred_score:.4f}", 
                            (10, 30), # Posição do texto
                            cv2.FONT_HERSHEY_SIMPLEX, 
                            1,        # Tamanho da fonte
                            (0, 255, 0), # Cor verde (BGR)
                            2)        # Espessura da linha

                combined_frame = np.hstack((original_frame_display, anomaly_map_colored))

                # 4. Visualização
                cv2.imshow("Inferencia em Tempo Real (Original | Mapa de Anomalia)", combined_frame)

                # Salva no disco para comparar
                cv2.imwrite("bgr_frame.jpg", frame)  # sem conversão
                cv2.imwrite("rgb_frame.jpg", cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))  # convertido


                # Saída ao pressionar 'q'
                if cv2.waitKey(1) & 0xFF == ord('q'):
                    print(f"{Colors.YELLOW}Saindo da inferência em tempo real.{Colors.RESET}")
                    break

    except KeyboardInterrupt:
        print(f"{Colors.YELLOW}Ctrl+C detectado. Encerrando ...{Colors.RESET}")
    except Exception as e:
        print(f"{Colors.RED}Ocorreu um erro durante o envio ou inferência: {e}{Colors.RESET}")
    finally:
        picam2.stop()
        if config["websocket"]:
            sock.close()
        if hasattr(cv2, "destroyAllWindows") and os.environ.get("DISPLAY"):
            cv2.destroyAllWindows()
        print(f"{Colors.YELLOW}Câmera e socket liberados.{Colors.RESET}")

def serve_inference_to_pi(model, config, sock, threshold=0.9):
    """
    Recebe um stream de imagens via TCP, executa inferência e envia uma flag de anomalia.
    """
    import struct
    import socket
    from datetime import datetime
    from pathlib import Path
    import os
    import threading
    import queue

    def recv_all(s, n):
        data = bytearray()
        while len(data) < n:
            packet = s.recv(n - len(data))
            if not packet:
                return None
            data.extend(packet)
        return bytes(data)

    # --- Configuração de Consenso ---
    CONSECUTIVE_ANOMALY_LIMIT = 10000 #20 # Limite de flags seguidas
    anomaly_streak = 0            # Contador de flags consecutivas
    inference_count = 0

    image_size = config["image_size"]

    # Inicializa o CaboTracker com crop de 640px para estabilidade de streaming/tracking
    tracker = CaboTracker(crop_output_size=640)

    # CONFIGURAÇÃO DA THREAD para o salvamento das imagens não atrasar a execução 
    # Cria a fila. 'maxsize=0' significa tamanho infinito (cuidado com memória RAM)
    image_save_queue = queue.Queue(maxsize=50)

    def worker_save_images():
        """
        Esta função roda em uma linha do tempo paralela (Thread).
        Ela fica em loop infinito esperando algo cair na fila para salvar.
        """
        print(f"[{Colors.GREEN}THREAD{Colors.RESET}] Worker de salvamento iniciado.")
        
        while True:
            # 1. Pega o item da fila (Bloqueia se estiver vazia, esperando chegar algo)
            item = image_save_queue.get()
            
            if item is None: break # Sinal para matar a thread quando fechar o programa
            
            # Desempacota os dados que você mandou
            filepath, image = item
            
            try:
                # 2. A operação lenta acontece AQUI, sem travar o robô
                cv2.imwrite(filepath, image)
                # print(f"Salvo: {filepath}") # Opcional (prints gastam tempo também)
            except Exception as e:
                print(f"Erro ao salvar imagem: {e}")
            finally:
                # Avisa a fila que esse item foi processado
                image_save_queue.task_done()

    # Inicia a Thread assim que o programa começa
    save_thread = threading.Thread(target=worker_save_images, daemon=True)
    save_thread.start()
    # --- Lógica de criação de diretório de inferência ---
    # 1. Obtém a data e hora atuais
    current_timestamp = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
    # 2. Cria o caminho para a nova pasta de inferência
    inference_dir = Path("inference_results") / f"inference_{current_timestamp}"

    # 3. Cria o diretório (se ele não existir)
    os.makedirs(inference_dir, exist_ok=True)
    print(f"[{Colors.GREEN}Diretório de Salvamento{Colors.RESET}] Criando pasta para resultados de inferência: {inference_dir}")

    # Inicializa o Log CSV
    log_csv_path = inference_dir / "metricas_deteccao.csv"
    import csv
    with open(log_csv_path, mode='w', newline='') as csv_file:
        writer = csv.writer(csv_file, delimiter=';')
        writer.writerow(['Frame', 'Timestamp', 'Score', 'Tempo_Inferencia_s', 'Decisao'])

    # Pré-processamento: as mesmas transformações usadas no treinamento
    transform_for_model = v2.Compose([
        v2.Resize((image_size, image_size)),
        v2.ToTensor(),
    ])

    if hasattr(model, 'eval'): model.eval() # Coloca o modelo em modo de avaliação
    
    if not sock:
        print(f"[{Colors.RED}Erro{Colors.RESET}] Conexão de rede não estabelecida. Abortando coleta.")
        return

    sock.settimeout(0.5)
    t_limite = time.time() + 3.0
    try:
        while time.time() < t_limite:
            if not sock.recv(65536):
                raise ConnectionError("Conexao encerrada pela ESP")
    except socket.timeout:
        pass                        # 0,5 s sem chegar nada: o socket esta limpo

    print(f"[{Colors.CYAN}SYNC-PC{Colors.RESET}] Enviando comando 'M' para a Pi...")
    sock.settimeout(10.0)
    sock.sendall(b'M')
    response = recv_all(sock, 3)
    if response is None:
        raise ConnectionError("Conexão encerrada antes do ACK do comando 'M'")
    if response != b'ACK':
        raise ConnectionError(f"ACK inválido para o comando 'M': {response!r}")
    print(f"[{Colors.GREEN}SYNC{Colors.RESET}] Confirmação (ACK) recebida. Comando 'M' concluído.")
    sock.settimeout(3.0) # Evita travamento eterno se o Wi-Fi da P4 cair
        
    # Loop principal de inferência
    decision_buffer = None
    try:    
        while True:
            # 1. Recebe o tamanho da imagem
            t_inicio = time.perf_counter()
            image_size_data = recv_all(sock, 4)
            if not image_size_data: 
                print(f"[{Colors.YELLOW}Inferência{Colors.RESET}] Pi encerrou o stream.")
                break
            message_size = struct.unpack("!I", image_size_data)[0]
            
            # 2. Recebe a imagem completa
            image_data = recv_all(sock, message_size)
            if not image_data:
                break


            # Transforma os bytes crus da rede diretamente em um array numpy
            np_arr = np.frombuffer(image_data, dtype=np.uint8)
            # Decodifica o JPEG para Matriz de Imagem (BGR)
            decoded_image = cv2.imdecode(np_arr, cv2.IMREAD_COLOR)

            # 3. Aplica o CaboTracker para estabilização/crop do cabo
            #decoded_image = tracker.track(decoded_image)

            # 4. Executa a inferência
            t_recepcao = time.perf_counter()

            original_img_pil = Image.fromarray(cv2.cvtColor(decoded_image, cv2.COLOR_BGR2RGB))
            _, anomaly_map, pred_score, pred_mask = predict_image(model, original_img_pil, transform_for_model, image_size)
            
            # 5. Obtém a flag de anomalia
            is_anomaly = check_for_anomaly_by_score(pred_score, threshold)
            # is_anomaly = check_for_anomaly_by_area(pred_mask, 100, threshold)

            # LÓGICA DE DECISÃO E RESPOSTA
            t_inf = time.perf_counter() 
            response = b'N'

            # CASO 1: O humano apertou algo no frame anterior?
            if decision_buffer == 'A':
                response = b'A' # Trava total
                anomaly_streak = 0
                decision_buffer = None
                print(f"[{Colors.RED}Operador{Colors.RESET}] Anomalia CONFIRMADA.")
            elif decision_buffer == 'N':
                response = b'N' # Libera
                anomaly_streak = 0 # Reseta contagem da IA
                decision_buffer = None # Consumimos o comando, volta a monitorar
                print(f"[{Colors.YELLOW}Operador{Colors.RESET}] Anomalia REJEITADA (Falso Positivo).")
            else:
                # --- Lógica de Consenso ---
                # 2. Autonomia por consenso longo: se atingir o limite, confirma sozinho com 'A'
                if is_anomaly:
                    anomaly_streak += 1
                    print(f"[{Colors.YELLOW}Alerta{Colors.RESET}] Anomalia detectada. Streak: {anomaly_streak}/{CONSECUTIVE_ANOMALY_LIMIT}")
                    if anomaly_streak >= CONSECUTIVE_ANOMALY_LIMIT:
                        response = b'A' # Atingiu o limite, confirma anomalia sozinho para acionar a queima/atuação
                        anomaly_streak = 0
                        print(f"[{Colors.RED}Automático{Colors.RESET}] Limite de {CONSECUTIVE_ANOMALY_LIMIT} frames atingido. Anomalia CONFIRMADA automaticamente (Enviando 'A').")
                    else:
                        response = b'P' # Qualquer anomalia antes disso já pausa o robô imediatamente
                        print(f"[{Colors.CYAN}Automático{Colors.RESET}] Anomalia pontual detectada. Robô PAUSADO ('P').")
                else:
                    anomaly_streak = 0
                    response = b'N'

            # Envio imediato da resposta
            sock.sendall(response)

            # Pós-processamento para visualização com OpenCV:
            anomaly_map_normalized = (anomaly_map * 255).astype(np.uint8)
            anomaly_map_resized = cv2.resize(anomaly_map_normalized, 
                                            (decoded_image.shape[1], decoded_image.shape[0]),
                                            interpolation=cv2.INTER_LINEAR)


            # Aplica um mapa de cores (heatmap) para melhor visualização
            anomaly_map_colored = cv2.applyColorMap(anomaly_map_resized, cv2.COLORMAP_JET)

            timestamp = int(time.time() * 1000)

            # Salva os dados no CSV a cada frame
            with open(log_csv_path, mode='a', newline='') as csv_file:
                writer = csv.writer(csv_file, delimiter=';')
                writer.writerow([inference_count, timestamp, round(pred_score, 4), round(t_inf-t_recepcao, 4), response.decode()])
            # Salva as imagens
            fname_original = str(inference_dir / f"{inference_count:04d}_{timestamp}_original.jpg")
            fname_map = str(inference_dir / f"{inference_count:04d}_{timestamp}_anomaly_map_{pred_score:.4f}.jpg")
                      
            try:
                image_save_queue.put((fname_original, decoded_image.copy()), block=False)
                image_save_queue.put((fname_map, anomaly_map_colored.copy()), block=False)
                print(f"Imagens enviadas para fila (Frame {inference_count})")
            except queue.Full:
                print("Aviso: Fila de salvamento cheia, pulando este frame.")

            inference_count += 1

            # CRIANDO A MÁSCARA PERFEITA: 
            # Tudo que no mapa de calor for maior ou igual ao SEU threshold, vira contorno.
            # Se o is_anomaly for True, é matematicamente garantido que haverá desenho aqui.
            custom_pred_mask = (anomaly_map >= 0.3).astype(np.uint8) * 255

            decoded_image = apply_pred_mask_on_image(decoded_image, custom_pred_mask, color=(0,0,255))
            combined_frame = np.hstack((decoded_image, anomaly_map_colored))
            new_size = 640
            combined_frame = cv2.resize(combined_frame, (2*new_size,new_size), interpolation=cv2.INTER_LINEAR)

            # Desenha status na tela
            color = (0,0,255) if response in [b'P', b'A'] else (0,255,0)
            text = f"Score: {pred_score:.4f}"
            cv2.putText(combined_frame, text, (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, color, 2)             # Adiciona o score na imagem original para display


            if response == b'P':
                cv2.putText(combined_frame, "ANOMALIA - Confirmar (Y/N)?", (10, 60), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (255, 0, 0), 2)
            
            cv2.imshow("Inferencia (Original | Mapa de Anomalia)", combined_frame)

            # LEITURA DE TECLADO 
            key = cv2.waitKey(1) & 0xFF 

            # Saída ao pressionar 'q'
            if key == ord('q'):
                sock.sendall(b'Q')
                print(f"{Colors.YELLOW}Saindo da inferência em tempo real.{Colors.RESET}")
                break
            elif anomaly_streak > 0 or response in [b'P', b'A']:
                # Se apertar tecla, armazena para o PRÓXIMO loop
                if key == ord('y'):
                    decision_buffer = 'A'
                elif key == ord('n'):
                    decision_buffer = 'N'

            t_final = time.perf_counter()

            is_anomaly = response in [b'P', b'A']
            print(f"[{t_final - t_inicio:.2f}s (Inf.:{t_inf-t_recepcao:.3f}s | Rede: {t_recepcao-t_inicio:.2f} | Visual: {t_final-t_inf:.2f})] Score: {pred_score:.4f}, Anomalia: {is_anomaly}. Enviando flag...")

    except socket.timeout:
        print(f"[{Colors.YELLOW}Inferência{Colors.RESET}] Timeout. A Pi parou de enviar frames.")
    except ConnectionResetError:
        print(f"{Colors.YELLOW}Conexão com a Raspberry Pi encerrada. Reiniciando...{Colors.RESET}")
    except Exception as e:
        print(f"{Colors.RED}Erro inesperado: {e}{Colors.RESET}")
        raise e
    finally:
        # Limpeza da Thread
        image_save_queue.put(None)
        save_thread.join()       
        cv2.destroyAllWindows()
    
# Abordagem é a mais simples.
# Pode ser menos eficaz para anomalias pequenas que não elevam significativamente o score total da imagem.
def check_for_anomaly_by_score(pred_score: float, threshold: float = ANOMALY_SCORE) -> bool:
    """
    Verifica se uma imagem contém anomalias com base em seu score de anomalia.

    Args:
        pred_score: O score de anomalia da imagem inteira.
        threshold: O limiar para classificar uma imagem como anômala.

    Returns:
        True se a imagem for anômala, False caso contrário.
    """
    return pred_score >= threshold

# Mais sensível a anomalias localizadas, independentemente do score total da imagem.
# Pode ser sensível a ruído, detectando pequenos grupos de pixels anômalos que não representam um defeito real.
def check_for_anomaly_by_area(pred_mask: np.ndarray, min_area_threshold: int = 100, threshold: float = ANOMALY_SCORE) -> bool:
    """
    Verifica se a área de anomalia na máscara é maior que um limiar de pixels.

    Args:
        pred_mask: A máscara de anomalia binária.
        min_area_threshold: O número mínimo de pixels de anomalia para classificar.

    Returns:
        True se a área de anomalia for maior que o limiar, False caso contrário.
    """
    anomaly_pixels = np.sum(pred_mask > threshold)
    return anomaly_pixels > min_area_threshold
