# Navegação Autônoma de Robô Móvel com GBPF e EKF

Projeto de navegação autônoma para um robô móvel com acionamento diferencial, integrando planejamento de trajetória pelo algoritmo **Goal-Biased Probabilistic Foam (GBPF)**, localização por meio do **Filtro de Kalman Estendido (EKF)** e percepção visual com **OpenCV**.

O sistema combina informações provenientes da câmera e da odometria para estimar a pose do robô, planejar caminhos em um ambiente com obstáculos e executar trajetórias até uma configuração desejada.

## Componentes do sistema

| Componente | Função |
|---|---|
| GBPF | Planejamento de caminhos livres de obstáculos. |
| EKF | Fusão sensorial e estimação da pose do robô. |
| OpenCV | Processamento das imagens e identificação do ambiente e dos marcadores. |
| Odometria | Fornecimento de informações de movimento a partir dos encoders. |
| Firmware embarcado | Acionamento dos motores e comunicação com o computador. |

## Plataforma robótica

A plataforma física consiste em um robô móvel com acionamento diferencial, composto por duas rodas motrizes e uma roda boba de apoio.

A percepção visual utiliza um smartphone executando o aplicativo Iriun Webcam, responsável por transmitir o vídeo por meio da rede local ao computador responsável pelo processamento.

O ambiente de navegação consiste em uma superfície branca delimitada por marcas escuras, que representam os limites da arena e os obstáculos internos.

## Visão computacional

O processamento visual é realizado com a biblioteca OpenCV. A partir dos quadros capturados pela câmera, o sistema identifica a região navegável, os obstáculos e os marcadores utilizados na localização do robô.

O processamento da imagem envolve:

- Conversão para escala de cinza e limiarização para identificação das regiões escuras;
- Detecção de bordas pelo algoritmo de Canny;
- Dilatação e fechamento morfológico;
- Extração e análise dos contornos;
- Construção de uma máscara representando o espaço navegável.

O maior contorno identificado é interpretado como a fronteira da arena, enquanto os demais contornos relevantes representam obstáculos internos.

Para otimizar o cálculo das distâncias entre as posições do robô e os obstáculos, utiliza-se a transformada de distância, implementada pela função `cv2.distanceTransform`. O resultado é convertido para centímetros utilizando os parâmetros de calibração da câmera.

A localização visual do robô é realizada por meio de dois marcadores:

- **Marcador vermelho:** utilizado para determinar a posição do centro do robô;
- **Marcador amarelo:** utilizado em conjunto com o marcador vermelho para estimar sua orientação.

A escala de conversão entre pixels e centímetros é obtida experimentalmente, adotando-se aproximadamente 5,99 pixels/cm no eixo horizontal e 5,83 pixels/cm no eixo vertical.

## Planejamento de trajetória — PFM e GBPF

### Método da Espuma Probabilística (PFM)

O Método da Espuma Probabilística (PFM) representa o espaço de configurações do robô por meio de uma coleção de regiões livres denominadas bolhas.

Cada bolha é centrada em uma configuração livre e possui um raio determinado pela distância até o obstáculo mais próximo. Dessa forma, a região representada pela bolha permanece livre de obstáculos.

A união dessas bolhas forma a espuma probabilística, que é construída incrementalmente a partir de uma configuração inicial. Novas bolhas são geradas sobre a superfície livre das bolhas existentes, formando uma árvore de busca.

A interseção entre duas bolhas consecutivas representa uma região de conexão denominada escotilha. Essas conexões permitem recuperar um caminho entre a configuração inicial e a configuração final por meio dos ponteiros de parentesco da árvore.

Para limitar o crescimento da espuma, são utilizados dois parâmetros:

- **Raio mínimo (`r_min`):** controla o tamanho mínimo permitido para uma bolha e influencia a capacidade do algoritmo de atravessar passagens estreitas;
- **Parâmetro `K`:** regula a quantidade de bolhas-filhas geradas durante a expansão.

No PFM clássico, a expansão ocorre em ordem de largura, explorando as bolhas de uma mesma geração antes de avançar para a geração seguinte.

### Goal-Biased Probabilistic Foam (GBPF)

Embora o PFM permita explorar o espaço livre, sua expansão não considera diretamente a posição do objetivo. Consequentemente, parte do esforço computacional pode ser direcionada a regiões que não contribuem para alcançar a configuração desejada.

O GBPF introduz um mecanismo de viés na amostragem do ponto auxiliar, utilizando uma probabilidade denominada `p_bias`.

Com essa probabilidade, o ponto auxiliar corresponde diretamente ao objetivo. Caso contrário, mantém-se a amostragem uniforme no espaço de configurações.

Assim, o método combina duas estratégias:

- **Exploração:** amostragem uniforme do espaço;
- **Aproveitamento:** direcionamento da expansão para o objetivo.

O parâmetro `p_bias` controla o compromisso entre essas estratégias. Valores baixos aproximam o comportamento do PFM clássico, enquanto valores elevados concentram a expansão nas regiões próximas ao objetivo, podendo reduzir a exploração de caminhos alternativos.

## Estimação de pose — Filtro de Kalman Estendido (EKF)

A execução de trajetórias exige uma estimativa contínua da posição e da orientação do robô. Para isso, utiliza-se um Filtro de Kalman Estendido, combinando informações da odometria e da percepção visual.

O vetor de estado do filtro representa três variáveis:

- Posição no eixo X;
- Posição no eixo Y;
- Orientação angular do robô.

O EKF aproxima a distribuição de probabilidade do estado por uma distribuição Gaussiana, caracterizada por uma estimativa média e uma matriz de covariância, que representa a incerteza associada à localização.

O funcionamento do filtro é dividido em duas etapas.

### Predição

A etapa de predição utiliza o modelo cinemático do robô diferencial para estimar sua pose a partir das velocidades linear e angular fornecidas pela odometria.

O modelo considera o deslocamento realizado durante um intervalo de tempo, levando em conta a orientação atual e as velocidades do robô. Quando a velocidade angular é suficientemente pequena, utiliza-se uma aproximação de movimento retilíneo.

A incerteza da estimativa também é propagada por meio da matriz jacobiana do modelo de movimento e da covariância do ruído de processo.

### Correção

Na etapa de correção, as observações visuais são utilizadas para ajustar a estimativa obtida na predição.

O marcador vermelho fornece as coordenadas da posição do robô. Quando o marcador amarelo também é detectado, sua orientação pode ser estimada e incorporada ao filtro.

A diferença entre a observação recebida e a posição prevista pelo modelo é denominada inovação. A partir dela, o ganho de Kalman determina o peso atribuído à medição visual em relação à estimativa anterior.

A atualização da covariância utiliza a forma de Joseph, contribuindo para preservar a simetria e a semidefinitude positiva da matriz.

A integração entre odometria e percepção visual permite corrigir parcialmente os erros acumulados durante o movimento, fornecendo uma estimativa de pose mais consistente para o sistema de controle.

## Controle do robô

A pose estimada pelo EKF é encaminhada ao controlador de alto nível, responsável pela execução dos pontos de passagem produzidos pelo planejador.

O sistema dispõe de dois modos de controle:

- **Controle de posição:** conduz o robô até as coordenadas do ponto de passagem, sem impor uma orientação final;
- **Controle de postura:** conduz o robô até a posição desejada e também realiza o alinhamento de sua orientação.

A transição entre rotação e translação utiliza uma estratégia de histerese. Quando o erro angular ultrapassa determinado limiar, o robô executa somente a rotação. Quando esse erro diminui abaixo de um segundo limiar, a translação é liberada.

As velocidades linear e angular são limitadas para respeitar os parâmetros de operação do robô.

## Tecnologias utilizadas

| Tecnologia | Aplicação |
|---|---|
| Python | Implementação do sistema de navegação e dos algoritmos. |
| OpenCV | Processamento de imagens, detecção de marcadores e identificação de obstáculos. |
| NumPy | Operações matriciais e manipulação de dados numéricos. |
| Comunicação serial | Troca de informações entre o computador e o firmware embarcado. |
| Iriun Webcam | Transmissão de vídeo do smartphone para o computador. |
| LaTeX | Documentação técnica e fundamentação teórica do projeto. |
| Git | Controle de versão do código-fonte. |
