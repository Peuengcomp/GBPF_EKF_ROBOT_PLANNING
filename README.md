# Navegação Autônoma de Robô Móvel com GBPF e EKF

Plataforma educacional de navegação autônoma para um robô móvel com acionamento diferencial. O projeto integra planejamento de trajetória pelo algoritmo **Goal-Biased Probabilistic Foam (GBPF)**, localização por meio do **Filtro de Kalman Estendido (EKF)** e percepção visual com **OpenCV**.

O sistema combina informações provenientes da câmera e da odometria para estimar a pose do robô, planejar caminhos em um ambiente com obstáculos e executar trajetórias até uma configuração desejada.

Projeto desenvolvido na disciplina **TEC220 – Sistemas Robóticos Autônomos**, do curso de Engenharia de Computação da Universidade Estadual de Feira de Santana (UEFS).

## Sumário

1. [Motivação](#motivação)
2. [Arquitetura do projeto](#arquitetura-do-projeto)
3. [Resultados](#resultados)
4. [Tecnologias utilizadas](#tecnologias-utilizadas)
5. [Limitações e trabalhos futuros](#limitações-e-trabalhos-futuros)
6. [Referências](#referências)
7. [Autores](#autores)

## Motivação

A navegação autônoma de robôs móveis reúne, em um mesmo problema, tópicos que costumam ser estudados separadamente: modelagem cinemática, visão computacional, planejamento de caminhos, estimação de estado e controle. Na formação em Engenharia de Computação, essa integração é difícil de ser percebida apenas pelas aulas teóricas, pois os erros de cada etapa se propagam para as seguintes.

Este trabalho foi desenvolvido com o objetivo de construir uma bancada em que os conceitos estudados pudessem ser implementados, testados e comparados em um robô real. Em vez de depender de equipamentos de custo elevado, a solução utiliza recursos acessíveis: um smartphone como câmera fixa, bibliotecas livres de visão computacional, um robô diferencial com comunicação por rádio e uma mesa com obstáculos de formas geométricas simples.

A escolha do GBPF como planejador tem também um propósito didático. Por ser um método baseado em amostragem, ele introduz as noções de espaço de configurações, espaço livre e distância ao obstáculo, e seu parâmetro `p_bias` torna explícito o compromisso entre explorar o ambiente e dirigir a busca ao objetivo. Já o EKF, com a câmera fixa como sensor de posição, permite estudar a fusão sensorial em um cenário no qual as fontes de erro (deriva da odometria, perda do marcador e detecções falsas) podem ser observadas e discutidas separadamente.

A contribuição do projeto não está em propor um novo algoritmo, mas em documentar uma implementação completa e reprodutível do GBPF integrado ao EKF, avaliada em ensaios reais, que sirva de apoio ao ensino de robótica móvel e como ponto de partida para extensões.

## Arquitetura do projeto

### Visão geral

```
Câmera fixa → Percepção (mapa + pose) → Planejador GBPF → Pontos de passagem
                                                                  ↓
Robô (cinemática inversa + PID) ← Controlador de posição ← EKF (odometria + câmera)
```

| Componente | Função |
|---|---|
| GBPF | Planejamento de caminhos livres de obstáculos. |
| EKF | Fusão sensorial e estimação da pose do robô. |
| OpenCV | Processamento das imagens e identificação do ambiente e dos marcadores. |
| Odometria | Fornecimento de informações de movimento a partir dos encoders. |
| Firmware embarcado | Acionamento dos motores e comunicação com o computador. |

### Plataforma robótica

A plataforma física consiste em um robô móvel com acionamento diferencial, composto por duas rodas motrizes e uma roda boba de apoio.

A percepção visual utiliza um smartphone executando o aplicativo Iriun Webcam, que transmite o vídeo (1280×720 pixels) pela rede local ao computador responsável pelo processamento. O computador executa a percepção, o planejamento, o EKF e o controle de alto nível, e se comunica com o firmware do robô por um enlace de rádio.

O ambiente de navegação é uma superfície branca delimitada por marcas escuras, que representam os limites da arena e os obstáculos internos.

### Visão computacional

O processamento visual é realizado com OpenCV e envolve:

- Conversão para escala de cinza e suavização por filtro Gaussiano;
- Detecção de bordas pelo algoritmo de Canny;
- Dilatação e fechamento morfológico;
- Extração e análise dos contornos;
- Construção de uma máscara representando o espaço navegável.

O maior contorno identificado é interpretado como a fronteira da arena, e os demais contornos acima da área mínima representam obstáculos internos. Contornos cujo centroide esteja próximo ao robô são descartados, para que o próprio robô não seja tratado como obstáculo.

Sobre a máscara navegável calcula-se a transformada de distância (`cv2.distanceTransform`), que permite obter o raio de cada bolha do planejador por consulta direta. O resultado é convertido para centímetros por escalas calibradas experimentalmente (aproximadamente 5,99 px/cm na horizontal e 5,83 px/cm na vertical).

A pose do robô é obtida por dois marcadores segmentados no espaço HSV:

- **Marcador vermelho:** posição do centro do robô;
- **Marcador amarelo:** usado com o vermelho para estimar a orientação.

A orientação inicial é a média circular de 15 quadros com o robô parado.

### Planejamento de trajetória: PFM e GBPF

O **Método da Espuma Probabilística (PFM)** representa o espaço livre do robô por uma coleção de regiões livres de colisão, chamadas **bolhas**. Cada bolha é centrada em uma configuração livre e tem raio igual à distância até o obstáculo mais próximo, de modo que toda a região da bolha é livre.

A união das bolhas forma a **espuma**, construída incrementalmente a partir de uma configuração inicial. Novas bolhas são geradas sobre a superfície das já existentes, formando uma árvore de busca. A interseção entre uma bolha-pai e sua filha é a **escotilha**, que conecta as duas regiões. A sequência de bolhas do início ao objetivo, recuperada pelos ponteiros de parentesco, é o **rosário**.

No PFM clássico, a expansão ocorre em largura e não considera a posição do objetivo, o que desperdiça esforço em regiões que não contribuem para o caminho.

O **GBPF** resolve isso com um viés na amostragem do ponto auxiliar: com probabilidade `p_bias` o ponto é o próprio objetivo; caso contrário, a amostragem é uniforme. Assim, o método combina **exploração** (amostragem uniforme) e **aproveitamento** (direcionamento ao objetivo). Valores baixos de `p_bias` aproximam o método da busca não direcionada, e valores altos podem concentrar a expansão em regiões sem saída.

Na implementação deste projeto, cada iteração gera no máximo uma bolha (não há limite de filhas por bolha, como no PFM clássico), até o limite total de iterações. O planejador falha se o início ou o objetivo não forem livres, ou se o raio inicial for menor que `r_min`. Os centros das bolhas do rosário são usados como pontos de passagem.

| Parâmetro | Valor |
|---|---|
| Raio mínimo da bolha, `r_min` | 15 cm |
| Probabilidade de viés, `p_bias` | 0,35 |
| Máximo de iterações, `N_max` | 12 000 |
| Passo de validação de segmentos | 0,5 cm |
| Raio de exclusão ao redor do robô | 16 cm |
| Área mínima de contorno | 400 px² |
| Fator de aproximação poligonal | 0,02 |
| Limiares de Canny | 40 / 120 |

### Estimação de pose: EKF

O EKF estima a pose do robô (posição em X, posição em Y e orientação) combinando odometria e percepção visual. A crença sobre a pose é representada por uma distribuição Gaussiana, com uma estimativa média e uma matriz de covariância que representa a incerteza.

- **Predição:** usa o modelo cinemático do robô diferencial e as velocidades linear e angular vindas da odometria, propagando também a incerteza. O ruído de processo cresce com o movimento.
- **Correção:** usa a pose observada pela câmera. O marcador vermelho fornece a posição e, quando o amarelo também é detectado, a orientação. A câmera observa diretamente o estado, então o modelo de observação é linear. A atualização da covariância usa a forma de Joseph, que preserva a simetria e a semidefinitude positiva da matriz.

Com o filtro desabilitado, o controlador recebe apenas a odometria integrada, e a câmera é usada somente para registro.

| Desvio padrão | x | y | θ |
|---|---|---|---|
| Covariância inicial, `P0` | 1 cm | 1 cm | 2° |
| Processo, `Q_base` | 0,2 cm | 0,2 cm | 0,5° |
| Medição, `R` | 1,2 cm | 1,2 cm | 4° |
| Permanente, `P` | 0,21 cm | 0,21 cm | 0,61° |

Os desvios de `R` foram definidos empiricamente.

### Controle do robô

A pose estimada pelo EKF é enviada ao controlador de alto nível, que executa os pontos de passagem produzidos pelo planejador. Há dois modos:

- **Controle de posição:** conduz o robô às coordenadas do ponto, sem impor orientação final;
- **Controle de postura:** conduz o robô à posição desejada e também alinha sua orientação.

Uma **histerese** separa a rotação pura da translação: se o erro angular passa de um limiar, o robô só gira; quando ele cai abaixo de outro limiar, a translação é liberada. As velocidades e suas variações são saturadas. O controle de baixo nível embarcado converte as velocidades em comandos das rodas por cinemática inversa e PID. Todos os experimentos de GBPF usaram o controle de posição.

| Parâmetro | Valor |
|---|---|
| Ganho linear / angular | 0,2 / 0,4 s⁻¹ |
| Velocidade linear / angular máxima | 0,1 m/s / 0,4 rad/s |
| Tolerância de posição | 2 cm |
| Limiar rotação → translação | 0,15 rad |
| Limiar translação → rotação | 0,45 rad |
| Aceleração linear / angular máxima | 0,15 m/s² / 1,0 rad/s² |
| Período nominal do laço | 10 ms |
| Watchdog de odometria | 0,5 s |

## Resultados

Foram realizadas seis missões na arena: quatro com o EKF (C1 a C4) e duas sem ele (S1 e S2). Em todas elas, o caminho foi planejado pelo GBPF a partir da imagem da câmera. Cada missão registrou, a cerca de 30 Hz, a estimativa usada pelo controlador, a odometria isolada, a medição da câmera e os comandos enviados.

A **posição medida pela câmera** é a referência. Três métricas foram calculadas:

- **Erro RMS** e **erro máximo**: distância ao segmento mais próximo do caminho planejado;
- **Distância final**: distância final ao destino.

### Resultados por missão

| Missão | EKF | Duração [s] | Erro RMS [cm] | Erro máx. [cm] | Dist. final [cm] |
|---|---|---|---|---|---|
| C1 | sim | 185,4 | 2,11 | 38,21 ᵃ | 2,03 |
| C2 | sim | 170,9 | 1,92 | 7,91 ᵇ | 1,99 |
| C3 | sim | 184,6 | 1,16 | 2,86 | 1,88 |
| C4 | sim | 170,2 | 0,73 | 1,97 | 0,95 |
| S1 | não | 88,6 | 2,67 | 6,60 | 7,46 |
| S2 | não | 87,1 | 5,30 | 9,47 | 9,27 |

ᵃ Detecção falsa do marcador por menos de 1 s. ᵇ Inclui o desvio após perda de referência.

### Comparação agregada

Para evitar a influência de eventos anormais, a comparação considera só as missões C3 e C4 (com EKF) contra S1 e S2 (sem EKF).

| Métrica [cm] | Com EKF | Sem EKF | Redução |
|---|---|---|---|
| RMS médio | 0,95 | 3,99 | 76% |
| Erro máximo médio | 2,42 | 8,04 | 70% |
| Distância final média | 1,42 | 8,37 | 83% |

O EKF reduziu as três métricas em pelo menos 70%. Nas quatro missões com o filtro, a distância final ficou próxima ou abaixo da tolerância de 2 cm do controlador. Nas missões sem o filtro, o robô terminou a pelo menos 7 cm do destino.

### Diferença em relação à câmera (missões com EKF)

| Missão | Odometria média [cm] | Odometria máx. [cm] | EKF média [cm] | EKF máx. [cm] |
|---|---|---|---|---|
| C1 ᵃ | 5,08 | 8,39 | 0,24 | 18,32 |
| C2 ᵇ | 425,37 | 575,70 | 1,49 | 374,35 |
| C3 | 14,17 | 26,97 | 0,24 | 3,29 |
| C4 | 5,96 | 9,26 | 0,22 | 2,62 |

ᵃ Excluídas as 24 amostras da detecção falsa; o máximo do EKF corresponde à recuperação posterior. ᵇ Inclui o salto de odometria; antes dele, a odometria tinha média de 6,20 cm e máximo de 8,03 cm.

### Observações

- **Deriva não percebida sem o EKF.** Na missão S1, o erro calculado pela odometria permaneceu abaixo de 1 cm, enquanto o erro medido pela câmera cresceu ao longo do percurso. O controlador, sem o filtro, não consegue identificar a deriva acumulada.
- **Com o EKF, o erro não cresce continuamente.** Na missão C3, o erro varia nas curvas e rotações e volta a valores próximos de zero após cada ponto de passagem. A incerteza estimada se estabiliza rapidamente.
- **Robustez a falhas de odometria.** Na missão C2 ocorreu um salto de 432 cm na odometria, possivelmente por dado de velocidade corrompido na comunicação serial. O erro do EKF voltou a menos de 10 cm em 2,7 s e a menos de 2 cm em 4,5 s.
- **Limitação do filtro.** Na missão C1, um objeto foi confundido com o marcador vermelho, a cerca de 60 cm do robô. Como o EKF não rejeita medições improváveis, a estimativa foi temporariamente deslocada em direção à falsa detecção.
- **Comandos.** A velocidade linear não passou de 0,06 m/s em nenhuma missão (limite de 0,1 m/s), e a angular atingiu o limite de 0,4 rad/s nas rotações mais acentuadas. A diferença entre as condições não está na geração dos comandos, mas na precisão da posição usada pelo controlador.
- **Cautela na interpretação.** A câmera é, ao mesmo tempo, fonte das medições do EKF e referência das métricas, e os destinos diferem entre as missões. Por isso a comparação deve ser lida como indicativa.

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

## Limitações e trabalhos futuros

- Comparar o GBPF com outros planejadores (por exemplo PRM, RRT e o PFM clássico);
- Adicionar rejeição automática de medições espúrias ao EKF;
- Avaliar mais repetições por condição. Cada condição foi executada poucas vezes, o que limita a generalização dos resultados.

## Referências

1. S. Thrun, W. Burgard e D. Fox, *Probabilistic Robotics*. MIT Press, 2005.
2. J.-C. Latombe, *Robot Motion Planning*. Kluwer Academic Publishers, 1991.
3. L. E. Kavraki et al., "Probabilistic roadmaps for path planning in high-dimensional configuration spaces", *IEEE Trans. Robotics and Automation*, vol. 12, n. 4, pp. 566–580, 1996.
4. S. M. LaValle, "Rapidly-exploring random trees: a new tool for path planning", Iowa State University, Tech. Rep., 1998.
5. Y. S. Silveira e P. J. Alsina, "A new robot path planning method based on probabilistic foam", LARS-SBR, 2016, pp. 217–222.
6. V. G. Santos, P. J. Alsina et al., "Safe path planning algorithms for mobile robots based on probabilistic foam", MDPI, 2021.
7. V. G. Santos et al., "Goal-biased, radius-biased, and heuristic-guided probabilistic foam", Alicia-Concytec, 2021.

## Autores

- Pedro Lucas Fernandes de Souza (pedrofernandeseng.comp@gmail.com)
- Wesley Ramos dos Santos (wesleysrw@gmail.com)

Engenharia de Computação, Universidade Estadual de Feira de Santana (UEFS), Bahia, Brasil.
