# O que é Otimização?

**Otimização** é o processo de encontrar os valores de determinados parâmetros que minimizam (ou maximizam) uma função. Em _Machine Learning_, esse conceito é a base de praticamente todo o processo de **treinamento de um modelo**.

Pensando em um caso como Regressão Linear, quando um modelo faz uma previsão $\hat{y}$, é necessário medir o quão distante essa previsão está do valor real $y$. Essa medida de erro é chamada de **Função de Custo** (ou Função de Perda, _Loss Function_), e o objetivo do treinamento é **ajustar os parâmetros do modelo** ($\theta$) para que essa função de custo seja a menor possível.

Ou seja, treinar um modelo nada mais é do que resolver um problema de otimização: encontrar o vetor $\theta$ que minimiza o erro entre as previsões e os valores reais.

Existem, basicamente, duas abordagens para resolver esse problema:

- **Métodos analíticos (forma fechada)**: calculam diretamente o valor ótimo de $\theta$ através de uma equação, sem precisar de iterações. Um exemplo é a *Normal Equation*, vista mais adiante.
- **Métodos iterativos**: ajustam os parâmetros aos poucos, passo a passo, até convergirem para um valor que minimize (ou aproxime o mínimo) da função de custo. O principal exemplo é o *Gradient Descent* e suas variações.

> [!NOTE]
> A escolha entre um método analítico e um iterativo depende, entre outros fatores, do tamanho do conjunto de dados e do número de *features* (variáveis) do problema. Métodos analíticos podem se tornar computacionalmente caros conforme o número de *features* cresce, enquanto os métodos iterativos tendem a escalar melhor.

<details>
<summary>Resumo do que vem a seguir</summary>

- Como medir o erro de um modelo através de uma função de custo (**MSE**)
- Como calcular o valor ótimo de $\theta$ de forma direta (**Normal Equation**)
- Como calcular esse valor de forma iterativa (**Gradient Descent** e variações)

</details>

<!-- Nova Seção --> <!-- Nova Seção --> <!-- Nova Seção --> <!-- Nova Seção --> <!-- Nova Seção --> <!-- Nova Seção --> <!-- Nova Seção --> <!-- Nova Seção -->

# Função de Custo

Para que um modelo possa ser otimizado, é necessário ter uma forma de **quantificar o erro** entre o valor previsto $\hat{y}$ e o valor real $y$. Essa quantificação é feita através de uma **Função de Custo** (*Cost Function*), também chamada de **Função de Perda** (*Loss Function*).

Existem diversas funções de custo possíveis, cada uma mais adequada a um tipo de problema. Neste material, a função utilizada será o **MSE** (*Mean Squared Error*, ou Erro Quadrático Médio), amplamente usada em problemas de regressão.

```math
MSE(X, h_{\theta}) = \frac{1}{m} \sum^{m}_{i = 1} (\theta^{T}x^{i} - y^{i})^{2}
```

<details>
<summary>Equation terms</summary>

- $m$: é o número de instâncias (amostras) no conjunto de dados.
- $\theta^{T}x^{i}$: é a previsão do modelo para a instância $i$ (equivalente a $\hat{y}^{(i)}$).
- $y^{i}$: é o valor real da instância $i$.

</details>

**Por que elevar ao quadrado?**
- **Evita o cancelamento de erros**: se o erro fosse apenas $(\hat{y} - y)$, um erro positivo poderia se cancelar com um erro negativo ao somar todas as instâncias, mascarando o desempenho real do modelo.
- **Penaliza erros grandes com mais intensidade**: como o erro é elevado ao quadrado, um erro de 4 unidades pesa 16 vezes mais que um erro de 1 unidade, e não apenas 4 vezes mais. Isso faz com que o modelo priorize corrigir os erros mais graves.
- **É diferenciável**: por ser uma função suave (sem "quinas"), é possível calcular sua derivada em qualquer ponto — o que é essencial para métodos como o *Gradient Descent*, que dependem do gradiente da função de custo para saber em qual direção ajustar os parâmetros.

> [!NOTE]
> O MSE não é a única função de custo possível. Outra métrica comum é o **MAE** (*Mean Absolute Error*), que usa o valor absoluto do erro em vez do quadrado. O MAE é menos sensível a *outliers* (valores muito fora do padrão), mas não é diferenciavel no ponto zero, o que dificulta seu uso em alguns métodos de otimização. Neste material, o foco será o MSE.

Com a função de custo definida, o problema de otimização passa a ser bem concreto: **encontrar o valor de $\theta$ que minimiza $MSE(\theta)$**. As próximas seções mostram duas formas de resolver isso — uma analítica (*Normal Equation*) e uma iterativa (*Gradient Descent*).


<!----------- New Section ----------->
# Linear Regression

Tendo definido o que é uma função de custo, esta seção apresenta o primeiro modelo ao qual ela será aplicada: a **Regressão Linear** (_Linear Regression_). Sua equação simplificada pode ser vista como:

```math
\hat{y} = \alpha + \beta X
```
<details>

<summary>Equation terms</summary>

- $\hat{y}$: É o valor predito.
- $\alpha$: É o valor constante que representa onde a linha intercepta o eixo vertical (eixo y), termo de interceptação, ou coeficiente linear.
- $\beta$: É o **Coeficiente Angular**, a inclinação.
- $X$: É a variável independente.
  
</details>


Em termos gerais, o modelo linear faz previsões calculando uma soma ponderada das _features_ de entrada, mais uma constante chamada de *bias* (também chamado de termo de intercepto). Essa representação simplificada funciona bem para uma única variável, mas se torna difícil de escrever manualmente conforme o número de *features* cresce. Por isso, é comum generalizá-la para múltiplas variáveis:


```math
\hat{y} = \theta_{0} + \theta_{1} x_{1} + \theta_{2} x_{2} + ... + \theta_{n} x_{n} 
```
<details>
<summary>Equation terms</summary>

- $\hat{y}$: É o valor predito.
- $\theta_{n}$: São os parâmetros do modelo (Pesos, ou _Weights_). $\theta_{0}$ é o bias (ou termo de interceptação) e $\theta_{1}$ até $\theta_{n}$ são pesos associados com cada uma das _features_.
- $x_{n}$: São os input Features das instâncias.
  
</details>

Mesmo essa forma generalizada ainda é pouco prática de manipular matematicamente à medida que $n$ cresce. Por isso, costuma-se representá-la de forma ainda mais concisa, através da forma vetorizada:

```math
\hat{y} = h_{\theta}(x) = \theta \cdot \textbf{x}

```


<details>
<summary>Equation terms</summary>

- $h_{\theta}$: é a função de hipótese, utilizando os parâmetros do modelo $\theta$.
- $\theta$: é o **vetor de parâmetros do modelo**, contendo o termo de bias $\theta_{0}$ e os pesos das features $\theta_{1}$ a $\theta_{n}$.
- $x$: é o **vetor de características da instância**, contendo $x_{0}$ a $x_{n}$, com $x_{0}$ sempre igual a 1.

</details>



> [!NOTE]
> $\theta \cdot x$: é o **produto escalar** dos vetores $\theta$ e $x$, que é igual a $\theta_{0} + \theta_{1} x_{1} + \theta_{2} x_{2} + ... + \theta_{n} x_{n}$


Como visto na seção anterior, é necessário utilizar uma função de custo para avaliar o quão bem o modelo performou. Neste caso, será utilizado o MSE. A equação abaixo demonstra a regressão linear usando a hipótese $h_{\theta}$ no conjunto de treinamento $X$:


```math

MSE(X, h_{\theta}) = \frac{1}{m} \sum^{m}_{i = 1} (\theta^{T}x^{i} - y^{i})^{2}

```


## The Normal Equation

Uma forma de encontrar o valor de $\theta$ que minimiza o MSE é através dos Mínimos Quadrados Ordinários, ou, _Normal Equation_. Trata-se de uma solução **analítica e direta**: ao invés de se aproximar do valor ótimo passo a passo, ela é obtida derivando a função de custo em relação a $\theta$ e igualando o resultado a zero, chegando diretamente ao ponto de mínimo.

```math

\hat{\theta} = (X^{T}X)^{-1} X^{T} y

```
<details>
<summary>Equation terms</summary>

- $\hat{\theta}$: é o valor de $\theta$ que minimiza a Função de Custo
- $y$: é o **vetor de alvo** contendo de $y^{(1)}$ a $y^{(m)}$. É o vetor de resultados reais, ou o "gabarito".

</details>



Escrito em formato de código:

```python
from sklearn.preprocessing import add_dummy_feature

X_b = add_dummy_feature(X) # add x0 = 1 to each instance
theta_best = np.linalg.inv(X_b.T @ X_b) @ X_b.T @ y
```

> [!TIP]
> Caso A e B sejam ambos arrays do NumPy, a operação `A @ B` é equivalente a `np.matmul(A, B)`.

Portanto, a maneira de prever um valor usando essas equações seria:

```python
X_new = np.array([[0], [2]])
X_new_b = add_dummy_feature(X_new) # add x0 = 1 to each instance
y_predict = X_new_b @ theta_best
y_predict

```

Da mesma forma, pode ser calculado utilizando a biblioteca SciKit-Learn.

```python
from sklearn.linear_model import LinearRegression

lin_reg = LinearRegression()
lin_reg.fit(X, y)
lin_reg.intercept_, lin_reg.coef_
lin_reg.predict(X_new)
```

## Computational Complexity

A complexidade computacional da _Normal Equation_ não é uniforme: ela varia dependendo se estamos falando do número de *features* ($n$) ou do número de instâncias ($m$).

- Em relação ao **número de features** ($n$), a complexidade fica entre $O(n^2)$ e $O(n^3)$, dependendo da implementação usada para a inversão da matriz $X^TX$ (uma matriz de dimensão $(n+1) \times (n+1)$). Isso significa que, se o número de *features* dobrar, o tempo de cálculo pode aumentar entre 4x e 8x — tornando esse método **muito lento para problemas com um grande número de variáveis**.
- Em relação ao **número de instâncias** ($m$), a complexidade é **linear** ($O(m)$), ou seja, dobrar o número de amostras dobra o tempo de execução, mas o método continua lidando bem com conjuntos de dados grandes, desde que caibam na memória.

> [!NOTE]
> Por essa característica, a Normal Equation é uma boa escolha quando o número de *features* é relativamente pequeno (até algumas centenas ou milhares), mas se torna impraticável quando esse número cresce muito. Nesses casos, é necessário recorrer a métodos iterativos, como o *Gradient Descent*, que serão vistos a seguir.







# Gradient Descent

Como visto na seção de Otimização, além dos métodos analíticos (como a *Normal Equation*), é possível resolver o problema de minimização da função de custo através de **métodos iterativos**. O *Gradient Descent* é o principal exemplo desse tipo de método: um algoritmo de otimização bastante genérico, capaz de ajustar parâmetros iterativamente para minimizar uma função de custo.

O algoritmo funciona medindo o **gradiente local** da função de erro em relação ao vetor de parâmetros $\theta$. O gradiente aponta na direção de **maior crescimento** da função de custo, por isso, para reduzir o erro o mais rápido possível, o algoritmo caminha na direção **oposta** ao gradiente. Esse processo se repete, ajustando $\theta$ a cada passo, até que o gradiente se aproxime de zero, indicando que um ponto de mínimo foi encontrado.

De forma geral, a atualização de $\theta$ a cada passo segue a equação:

```math
\theta ^{(next \: step)} = \theta - \eta \nabla _{\theta} MSE(\theta)
```

<details>
<summary>Equation terms</summary>

- $\theta^{(next\ step)}$: é o valor atualizado de $\theta$ após um passo do algoritmo.
- $\eta$: é a **Learning Rate** (taxa de aprendizado), hiperparâmetro que determina o tamanho do passo.
- $\nabla_{\theta} MSE(\theta)$: é o **vetor gradiente** da função de custo em relação a $\theta$.

</details>

> [!NOTE]
> Essa equação de atualização é a mesma para todas as variantes do Gradient Descent vistas a seguir (Batch, Stochastic e Mini-Batch) — a diferença entre elas está apenas em **como o gradiente $\nabla_{\theta} MSE(\theta)$ é calculado** em cada caso.

Em um caso normal, o método começa com um $\theta$ aleatório (chamado de *Random Initialization*), e vai melhorando gradualmente. A imagem abaixo demonstra como o *Gradient Descent* opera:

<img width="1273" height="562" alt="image" src="https://github.com/user-attachments/assets/8076a729-b65f-413f-aad5-0998581db743" />

<!--
![GradDesc_3](https://github.com/user-attachments/assets/eb202878-ed1b-4fdc-93a2-f6f2afbea50e)
-->

> [!NOTE]
> É interessante notar que, geralmente, o tamanho do passo é proporcional à inclinação da função de custo, então os passos vão gradualmente ficando menores conforme o custo se aproxima do mínimo.

Um parâmetro importante é o tamanho do passo, determinado pelo hiperparâmetro **Learning Rate** ($\eta$). A escolha desse valor afeta diretamente a **convergência** do algoritmo — ou seja, se ele vai encontrar uma boa solução, e em quanto tempo.

<!--
![GradDesc_2](https://github.com/user-attachments/assets/dc7af7e7-d143-4fdf-8aa8-3a1c40b83c0f)
-->
<img width="1156" height="177" alt="image" src="https://github.com/user-attachments/assets/283e29f9-1885-4617-a7b8-1ecb8c023a63" />

- A imagem da **esquerda** mostra quando a **Learning Rate é muito pequena**, o que faz o algoritmo precisar de muitas iterações e, portanto, demorar mais.
- A imagem **central** mostra quando a **Learning Rate é muito alta**, fazendo o algoritmo saltar de um lado para o outro do "vale", podendo até terminar em um ponto pior do que o inicial, geralmente falhando em encontrar uma boa solução.
- A imagem da **direita** mostra a possibilidade de existirem **Mínimos Locais**, que tendem a não ser tão bons quanto o **Mínimo Global**. A imagem mostra casos de início pela esquerda, o que faria o algoritmo ficar preso no **Mínimo Local**, e caso começasse pela direita, demoraria bastante até alcançar o **Mínimo Global**.

> [!NOTE]
> Para uma função convexa como o MSE aplicado à Regressão Linear, não existem mínimos locais — apenas um único mínimo global. Isso garante que o Gradient Descent sempre convirja para a solução ótima (desde que a *learning rate* seja adequada). Esse cenário de múltiplos mínimos locais, ilustrado acima, é mais comum em funções de custo não-convexas, como as encontradas em redes neurais.





## Batch Gradient Descent

Para aplicar a equação de atualização vista na introdução, é necessário primeiro calcular o **gradiente** da função de custo em relação a cada parâmetro $\theta_j$ do modelo — ou seja, calcular como pequenas variações em $\theta_j$ afetam o MSE. Essa derivada parcial é dada por:

```math
\frac{\partial}{\partial \theta _{j}}MSE(\theta) = 
\frac{2}{m}\sum_{i=1}^{m}(\theta^{T} x^{(i)} - y^{(i)}) x_{j}^{(i)}
```

Calculando essa derivada parcial para **todos** os parâmetros do modelo, é possível montar o **vetor gradiente**, descrito como $\nabla_{\theta} MSE(\theta)$:

```math
\nabla _{\theta} MSE(\theta) =
\begin{pmatrix}
  \frac{\partial}{\partial \theta_{0}}MSE(\theta) \\
  \frac{\partial}{\partial \theta_{1}}MSE(\theta) \\
  ... \\
  \frac{\partial}{\partial \theta_{n}}MSE(\theta)
\end{pmatrix}
= \frac{2}{m} X^{T} \cdot (X \cdot \theta - y)
```

> [!IMPORTANT]
> É justamente por esse cálculo utilizar o **conjunto de dados inteiro** ($X$ completo) a cada passo que este método é chamado de **Batch Gradient Descent** — em contraste com as variantes vistas a seguir (Stochastic e Mini-Batch), que usam apenas uma parte dos dados por iteração.

Com o vetor gradiente calculado, basta aplicar a fórmula de atualização já vista: subtrair de $\theta$ o gradiente multiplicado pela *learning rate* $\eta$.

```math
\theta ^{(next \: step)} = \theta - \eta \nabla _{\theta} MSE(\theta)
```

O código abaixo exemplifica como essa equação funciona:

```python

eta = 0.1  # learning rate
n_epochs = 1000 # number of iterations
m = len(X_b)  # number of instances

np.random.seed(42)
theta = np.random.randn(2, 1)  # randomly initialized model parameters

for epoch in range(n_epochs):
	gradients = 2 / m * X_b.T @ (X_b @ theta - y)
	theta = theta - eta * gradients

```

A imagem abaixo demonstra como diferentes valores de *learning rate* afetam o comportamento do algoritmo:

![GradDesc_5](https://github.com/user-attachments/assets/e3c47a34-6876-45f7-8edf-8b1aea07b2e0)

- **À esquerda**, uma **Learning Rate muito baixa**: é possível chegar à solução, mas vai demorar bastante.
- **No centro**, a **Learning Rate está adequada**, convergindo para a solução em poucas iterações.
- **À direita**, uma **Learning Rate muito alta**, fazendo o algoritmo divergir, se afastando cada vez mais da solução a cada passo.

> [!CAUTION]
> Apesar de eficaz, o Batch Gradient Descent tem uma desvantagem importante: como ele recalcula o gradiente usando **todas** as instâncias do conjunto de dados a cada passo, ele se torna **lento e computacionalmente caro** em conjuntos de dados muito grandes. É justamente essa limitação que motiva o uso do *Stochastic Gradient Descent*, visto na próxima seção.

> [!NOTE]
> É possível usar `GridSearch` (uma técnica de busca sistemática de hiperparâmetros, testando diferentes combinações de valores) para encontrar uma boa *learning rate*, mas é importante limitar o número de iterações para evitar treinos muito lentos durante essa busca.

> [!TIP]
> Como definir o número de iterações? Se for muito baixo, o modelo pode ficar longe da solução ideal; se for muito alto, o treino vai demorar demais. Uma solução possível é **definir um número grande de iterações** e interromper o algoritmo quando o vetor gradiente se tornar muito pequeno, quando sua norma for menor que um valor $\epsilon$ (a *tolerância*), o que indica que o Gradient Descent chegou perto do mínimo (**Near Minimum**). Esse é o mesmo princípio por trás dos parâmetros `tol` e `n_iter_no_change` do `SGDRegressor`, que serão vistos na seção seguinte.





## Stochastic Gradient Descent

Para entender o _Stochastic Gradient Descent_ (**SGD**), é importante retomar como funciona o _Batch Gradient Descent_ visto anteriormente.

- O **Batch Gradient Descent** usa **todo o conjunto de treinamento** para calcular o gradiente a cada passo, o que garante um caminho preciso até o mínimo, mas se torna lento quando o conjunto de dados é muito grande.
- O **Stochastic Gradient Descent** escolhe **uma única instância aleatória** (uma única amostra, como, por exemplo, $x^{(42)}$ e $y^{(42)}$) do conjunto de treinamento a cada passo, e calcula o gradiente com base apenas nessa instância.

Como cada iteração processa apenas uma instância em vez de $m$ instâncias, o custo computacional de cada passo é muito menor — isso permite realizar muito mais atualizações de $\theta$ no mesmo intervalo de tempo, tornando o algoritmo significativamente **mais rápido** por iteração, mesmo que cada atualização individual seja menos precisa.

A fórmula do gradiente, nesse caso, é calculada sobre uma única instância $(x^{(i)}, y^{(i)})$, e não sobre a média das $m$ instâncias:

```math
\nabla_{\theta} MSE(\theta)_{SGD} = 2 \, x^{(i)T} (\theta^{T} x^{(i)} - y^{(i)})
```

> [!NOTE]
> Note que, diferente da fórmula usada no Batch Gradient Descent, aqui **não há divisão por $m$** — já que o gradiente está sendo calculado com base em uma única instância, e não em uma média sobre todo o conjunto de dados.

A natureza estocástica (aleatória) do SGD torna o algoritmo muito menos regular que o Batch Gradient Descent: enquanto o Batch GD reduz suavemente até o mínimo, o SGD **se aproxima do mínimo**, mas continua "saltando" ao seu redor, sem se estabilizar completamente. Essa mesma imprecisão, porém, tem um efeito colateral positivo: como o gradiente calculado a partir de uma única instância é "ruidoso", o algoritmo às vezes consegue **escapar de mínimos locais**, ao invés de ficar preso neles como poderia acontecer com uma trajetória mais suave.

> [!NOTE]
> Em resumo, a aleatoriedade é **boa** porque evita mínimos locais, e **ruim** porque impede o algoritmo de se estabilizar exatamente no mínimo.

Em outras palavras, existe um trade-off central entre as duas abordagens: o **Batch GD é mais preciso, porém mais lento**; o **SGD é mais rápido, porém mais instável**. Esse é justamente o equilíbrio que o *Mini-Batch Gradient Descent*, visto na próxima seção, tenta alcançar.

Uma forma de reduzir o problema causado pela aleatoriedade é diminuir gradualmente a _learning rate_, começando com valores grandes para evitar mínimos locais, e diminuindo até que um mínimo global seja estabelecido — um processo chamado de _simulated annealing_. A função que determina a _learning rate_ a cada iteração é chamada de _learning schedule_.

> [!CAUTION]
> Se a learning rate diminuir **rápido demais**, o algoritmo pode ficar preso em mínimos locais; se diminuir **devagar demais**, pode continuar "saltando" ao redor do mínimo por muito tempo.

```python

n_epochs = 50
t0, t1 = 5, 50  # learning schedule hyperparameters


def learning_schedule(t):
	return t0 / (t + t1)
 

np.random.seed(42)
theta = np.random.randn(2, 1)  # random initialization


for epoch in range(n_epochs):
	for iteration in range(m):
		random_index = np.random.randint(m)
		xi = X_b[random_index : random_index + 1]
		yi = y[random_index : random_index + 1]
		gradients = 2 * xi.T @ (xi @ theta - yi)  # for SGD, do not divide by m
		eta = learning_schedule(epoch * m + iteration)
		theta = theta - eta * gradients

```

É possível realizar a regressão linear usando SGD através da biblioteca `SGDRegressor` do Scikit-Learn. A função opera até atingir o número máximo de épocas, definido como 1000 (`max_iter`), **ou** até que o decaimento seja menor que o valor definido de $10^{-5}$ (`tol`) em um intervalo de 100 épocas (`n_iter_no_change`). Ela começa com uma *learning Rate* de 0.01 (`eta0`).

```python
from sklearn.linear_model import SGDRegressor

sgd_reg = SGDRegressor(max_iter=1000, tol=1e-5, penalty=None, eta0=0.01,n_iter_no_change=100, random_state=42)

sgd_reg.fit(X, y.ravel())  # y.ravel() because fit() expects 1D targets
```

> [!NOTE]
> O parâmetro `penalty=None` indica que, por enquanto, nenhuma regularização está sendo aplicada. Esse parâmetro será detalhado mais adiante, na seção de **Regularized Linear Models**, onde valores como `"l2"` e `"l1"` serão usados para aplicar Ridge e Lasso Regression, respectivamente.





## Mini-Batch Gradient Descent

O _Mini-Batch Gradient Descent_ funciona como um meio-termo entre o _Batch Gradient Descent_ e o _Stochastic Gradient Descent_: em vez de calcular o gradiente usando **todo** o conjunto de dados (Batch) ou **uma única instância** (Stochastic), ele calcula o gradiente usando um **pequeno subconjunto aleatório** de instâncias a cada passo, chamado de *mini-batch*.

O tamanho do *mini-batch* é um hiperparâmetro do algoritmo (comumente entre 10 e algumas centenas de instâncias, dependendo do problema), e sua definição impacta diretamente o comportamento do treinamento:

- **Mini-batches muito pequenos** aproximam o comportamento do algoritmo ao do SGD (mais rápido, porém mais instável).
- **Mini-batches muito grandes** aproximam o comportamento do algoritmo ao do Batch GD (mais estável, porém mais lento).

> [!NOTE]
> Um dos principais motivos práticos para o uso de Mini-Batch GD é o **aproveitamento de otimizações de hardware**, especialmente em GPUs. Operações vetorizadas sobre um pequeno lote de instâncias são processadas em paralelo de forma muito mais eficiente do que instância por instância (como no SGD), tornando o Mini-Batch GD uma escolha comum em cenários de treinamento de larga escala, como em redes neurais.

Em termos de comportamento de convergência, o Mini-Batch GD tende a ser **menos errático que o SGD** — já que o gradiente calculado sobre várias instâncias é menos "ruidoso" do que o calculado sobre uma única instância — mas ainda **não é tão suave quanto o Batch GD**, continuando a apresentar alguma oscilação ao se aproximar do mínimo.

> [!IMPORTANT]
> Resumindo as três variantes vistas até aqui:
> - **Batch GD**: usa todo o conjunto de dados a cada passo. Mais preciso e estável, porém mais lento e custoso computacionalmente.
> - **Stochastic GD**: usa uma única instância aleatória a cada passo. Mais rápido, porém mais instável, "saltando" ao redor do mínimo sem se estabilizar.
> - **Mini-Batch GD**: usa um pequeno subconjunto aleatório de instâncias a cada passo. Busca um equilíbrio entre velocidade e estabilidade, além de se beneficiar de otimizações de hardware para processamento paralelo.








# Learning Curves

Há casos em que não se sabe de antemão qual o grau ideal do polinômio a ser aplicado no ajuste dos dados. Se um grau muito baixo for escolhido, tende a ocorrer _underfitting_; se um grau muito alto for escolhido, tende a ocorrer _overfitting_. Uma prática comum para avaliar isso é o uso de _cross validation_.

Além desse método, também é possível usar as _Learning Curves_, que consistem em gráficos comparando o desempenho do modelo nos conjuntos de treinamento e validação em função do tamanho do conjunto de treinamento (ou da iteração de treino). Enquanto a _cross-validation_ fornece uma métrica agregada (um número que resume o desempenho do modelo), as _Learning Curves_ mostram **como esse desempenho evolui**, permitindo diagnosticar não só se o modelo tem um problema, mas também **que tipo de problema** (por exemplo, se o modelo se beneficiaria de mais dados de treinamento ou não).

Para construir essas curvas, o modelo é treinado várias vezes, usando subconjuntos de tamanhos crescentes do conjunto de treinamento, e o erro é medido em cada etapa tanto no conjunto de treinamento quanto no de validação. O código abaixo demonstra como gerar esse gráfico:

```python
from sklearn.model_selection import learning_curve

train_sizes, train_scores, valid_scores = learning_curve(
 LinearRegression(), X, y, train_sizes=np.linspace(0.01, 1.0, 40), cv=5, scoring="neg_root_mean_squared_error")

train_errors = -train_scores.mean(axis=1)
valid_errors = -valid_scores.mean(axis=1)

plt.plot(train_sizes, train_errors, "r-+", linewidth=2, label="train")
plt.plot(train_sizes, valid_errors, "b-", linewidth=3, label="valid")

plt.show()

```

> [!NOTE]
> O parâmetro `scoring="neg_root_mean_squared_error"` calcula o **RMSE** (raiz do erro quadrático médio), mas retorna o valor **negativo**. Isso ocorre porque, por convenção, o Scikit-Learn assume que "quanto maior o valor da métrica, melhor" — então, para uma métrica de erro (onde menor é melhor), o valor é armazenado como negativo. Por isso o código nega o resultado (`-train_scores`) antes de plotar, obtendo o RMSE real.

No gráfico gerado, o eixo horizontal representa o **tamanho do conjunto de treinamento** usado em cada rodada (`train_sizes`), e o eixo vertical representa o **erro** (RMSE, no exemplo do código). As duas curvas se comportam de maneira diferente:

- A **curva de treinamento** costuma começar baixa (com poucas instâncias, o modelo consegue se ajustar quase perfeitamente a elas) e vai **aumentando** conforme mais dados são adicionados, já que fica mais difícil ajustar perfeitamente um conjunto maior e mais diverso de instâncias.
- A **curva de validação** costuma começar alta (o modelo, treinado com poucos dados, generaliza mal) e vai **diminuindo** conforme mais dados de treinamento são usados, até estabilizar em um patamar (*plateau*).

> [!NOTE]
> Observando os gráficos, é possível identificar o comportamento do modelo. Em caso de **Underfitting**, as curvas de treinamento e validação ficam muito próximas uma da outra, porém com um erro alto. Em caso de **Overfitting**, observa-se uma distância considerável entre as curvas, com o conjunto de treinamento apresentando o menor erro.

Esse diagnóstico também orienta a ação prática a ser tomada:

- Em caso de **Underfitting**, adicionar mais dados de treinamento **não costuma ajudar muito** — as curvas já estão próximas, indicando que o problema está na capacidade do modelo (é necessário um modelo mais complexo, ou melhores _features_).
- Em caso de **Overfitting**, adicionar mais dados de treinamento **tende a ajudar** — conforme mais instâncias são usadas, a curva de treinamento se aproxima da curva de validação, reduzindo a distância entre elas.






# Regularized Linear Models

Quando o diagnóstico de uma _Learning Curve_ indica _overfitting_ (curvas de treinamento e validação distantes entre si), uma das formas de resolver esse problema é **regularizar** o modelo.

De forma geral, quanto menos **graus de liberdade** um modelo possui, mais difícil é para ele sofrer _overfitting_. "Graus de liberdade" se refere, aqui, à quantidade de parâmetros livres que o modelo pode ajustar, e à amplitude de valores que esses parâmetros podem assumir — quanto mais parâmetros livres (ou quanto maior a liberdade de cada um), mais fácil é para o modelo se ajustar não só ao padrão real dos dados, mas também ao **ruído** presente no conjunto de treinamento.

Uma forma simples de regularizar um modelo polinomial é reduzir o grau do polinômio, como visto anteriormente. Já em modelos lineares, a regularização costuma ser feita de outra forma: **restringindo os pesos** do modelo (os coeficientes ajustados para cada _feature_ de entrada). A lógica por trás disso é que pesos muito grandes tornam o modelo excessivamente sensível a pequenas variações nos dados de entrada (incluindo ruído), o que prejudica sua capacidade de generalizar para novos dados. Mantendo os pesos pequenos, o modelo tende a produzir previsões mais estáveis e generalizáveis.

As próximas seções apresentam três formas distintas de restringir os pesos de um modelo linear> **Ridge Regression**, **Lasso Regression** e **Elastic Net Regression**. Além de uma abordagem alternativa de regularização, que não atua sobre os pesos, mas sim sobre o **momento de parar o treinamento**: o **Early Stopping**.




## Ridge Regression

Como visto na introdução, uma forma de regularizar um modelo linear é restringindo seus pesos. A _Ridge Regression_ é a primeira forma concreta disso: ela atua como uma versão regularizada da _Linear Regression_, adicionando um termo de regularização à função de custo (MSE) para penalizar modelos com pesos (ou coeficientes, os parâmetros ajustados para cada _feature_ de entrada) muito grandes, buscando mantê-los pequenos e, assim, evitar o _overfitting_.

Nessa regressão, o hiperparâmetro $\alpha$ controla o quanto o modelo será regularizado: quanto maior o valor de $\alpha$, maior o peso dado ao termo de penalização em relação à minimização do próprio MSE — ou seja, existe um trade-off explícito entre ajustar bem os dados de treinamento e manter os pesos pequenos. Quando $\alpha$ é definido como 0, o termo de penalização desaparece e o resultado é equivalente a uma Linear Regression comum. A equação da função de custo da Ridge Regression é:

```math

J(\theta) = MSE(\theta) + \frac{\alpha}{m} \sum^{n}_{i=1} \theta^{2}_{i}
```

> [!NOTE]
> Note que o somatório do termo de penalização começa em $i=1$, e não em $i=0$ — ou seja, o termo de bias ($\theta_0$) **não é penalizado**, apenas os pesos associados às _features_ ($\theta_1$ a $\theta_n$).

A equação também pode ser representada em sua forma fechada:

```math

\hat{\theta} = (X^{T}X + \alpha A)^{-1} X^{T} y

```

> [!NOTE]
> O termo **A** representa uma matriz identidade de dimensão $(n+1) \times (n+1)$, onde o valor 1 localizado no canto superior esquerdo é substituído por um 0, correspondente ao termo de bias — reforçando, também na forma fechada, que o bias não é penalizado.

Assim como a Linear Regression podia ser resolvida tanto pela Normal Equation (forma fechada) quanto por Gradient Descent (forma iterativa), a Ridge Regression também pode ser resolvida das duas formas. A forma mais comum de aplicar a Ridge Regression em forma fechada com o Scikit-Learn é:

```python
from sklearn.linear_model import Ridge

ridge_reg = Ridge(alpha=0.1, solver="cholesky")
ridge_reg.fit(X, y)
ridge_reg.predict([[1.5]])
```

Usando SGD para isso:

```python
sgd_reg = SGDRegressor(penalty="l2", alpha=0.1 / m, tol=None, max_iter=1000, eta0=0.01, random_state=42)
...
...
sgd_reg.fit(X, y.ravel()) # y.ravel() because fit() expects 1D targets
sgd_reg.predict([[1.5]])
```

O hiperparâmetro `penalty = "l2"` é o que determina o tipo de regularização usada — o nome vem da **norma L2** (soma dos quadrados dos pesos), que é justamente o tipo de penalização usada pela Ridge Regression. Esse `penalty` equivale à Ridge Regression, junto com o ajuste do hiperparâmetro `alpha = 0.1/m`.

> [!IMPORTANT]
> Uma característica marcante da Ridge Regression é que, por usar a norma L2, ela **reduz os pesos do modelo, mas nunca os elimina totalmente** — ou seja, mesmo com um $\alpha$ alto, os pesos se aproximam de zero, mas raramente chegam exatamente a zero. Essa característica será contrastada com a Lasso Regression, vista a seguir, que usa uma norma diferente (L1) e é capaz de zerar pesos completamente.




## Lasso Regression

_Least absolute shrinkage and selection operator regression_ (ou Lasso Regression) é outra forma de regularização da Linear Regression, seguindo a mesma lógica geral da Ridge Regression vista anteriormente — mas usando uma norma diferente para penalizar os pesos.

Enquanto a Ridge Regression usa a norma $\ell_2$ (soma dos quadrados dos pesos), a Lasso Regression usa a norma $\ell_1$ (soma dos **valores absolutos** dos pesos), multiplicada por um coeficiente $2\alpha$:

```math
J(\theta) = MSE(\theta) + 2 \alpha \sum^{n}_{i=1} |\theta_{i}|
```

Uma diferença importante em relação à Ridge Regression é que a Lasso Regression consegue **eliminar completamente** os pesos menos relevantes, tornando-os exatamente 0 — enquanto a Ridge apenas os reduz, sem nunca zerá-los. A imagem abaixo mostra a comparação entre as regressões Lasso e Ridge, assim como as normas $\ell_1$ e $\ell_2$:

![Ridge_Lasso](https://github.com/user-attachments/assets/840a325d-6708-4729-980f-ae58f6c6cb03)

- Os gráficos do **Canto Superior Esquerdo** representam a perda da norma $\ell_1$ ($|\theta_1| + |\theta_2|$), começando em $\theta_1 = 1$ e $\theta_2 = 0.5$. É possível observar a queda linear conforme se aproxima dos eixos. Nesse caso, $\theta_2 = 0$ é alcançado rapidamente, e então o gradient descent continua até alcançar $\theta_1 = 0$ (é possível observar uma oscilação nesse trecho final).
- Os gráficos do **Canto Superior Direito** demonstram a função de custo da **Lasso Regression** (MSE + perda de $\ell_1$). Os círculos brancos representam o gradient descent, começando em $\theta_1 = 0.25$ e $\theta_2 = -1$. O valor de $\theta_2$ chega a 0, e oscila até alcançar o mínimo global, representado pelo quadrado vermelho. Vale notar que, em caso de aumento do termo $\alpha$, o ótimo global se moveria para a esquerda ao longo da linha amarela, e caso diminuísse, se moveria para a direita.
- O gráfico do **Canto Inferior Esquerdo** representa a perda da norma $\ell_2$, começando em $\theta_1 = 1$ e $\theta_2 = 0.5$. É possível observar que ela se reduz em linha reta até a origem.
- O gráfico do **Canto Inferior Direito** demonstra a função de custo da **Ridge Regression** (MSE + perda de $\ell_2$). É possível observar que os gradientes se tornam menores conforme se aproximam do mínimo global, auxiliando a convergência. Também é visível que, conforme o parâmetro $\alpha$ aumenta, os pesos se aproximam da origem, mas nunca são eliminados.

> [!NOTE]
> A razão pela qual a Lasso Regression consegue zerar pesos, e a Ridge Regression não, está diretamente ligada ao formato de cada norma, visível nos gráficos acima: a norma $\ell_1$ tem um formato "com cantos" sobre os eixos (um losango, em duas dimensões), o que faz com que a trajetória do gradient descent frequentemente termine exatamente sobre um desses cantos — ou seja, com algum $\theta_i = 0$. Já a norma $\ell_2$ tem um formato suave e circular, sem cantos, o que faz com que o ponto de mínimo raramente caia exatamente sobre um eixo, apenas se aproximando dele.
>
> Esse mesmo formato "com cantos" da norma $\ell_1$ também explica a oscilação observada nos gráficos ao se aproximar de $\theta_i = 0$: o gradiente desse termo depende do **sinal** de $\theta_i$ (positivo ou negativo), e esse sinal muda abruptamente ao cruzar o zero — causando uma descontinuidade que faz o algoritmo oscilar de um lado para o outro antes de se estabilizar.

A forma de implementar isso usando a biblioteca Scikit-Learn é como no código abaixo, mas uma forma alternativa seria usando `SGDRegressor(penalty="l1", alpha=0.1)` — onde `"l1"` faz referência justamente à norma $\ell_1$ usada pela Lasso Regression:

```python
from sklearn.linear_model import Lasso

lasso_reg = Lasso(alpha=0.1)
lasso_reg.fit(X, y)

lasso_reg.predict([[1.5]])
```

> [!IMPORTANT]
> É importante notar que tanto a Ridge quanto a Lasso Regression são úteis, mas podem ser mais bem aplicadas em contextos diferentes. A **Lasso** é mais útil em problemas onde há muitas variáveis e algumas são irrelevantes para o problema (já que ela consegue eliminá-las por completo). A **Ridge**, por outro lado, tem melhor desempenho em dados onde todas, ou quase todas, as variáveis são úteis.






## Elastic Net Regression

Como visto na seção anterior, a Lasso Regression é útil para eliminar *features* irrelevantes, mas pode se comportar de forma um pouco errática quando existem **várias *features* fortemente correlacionadas entre si**, nesses casos, ela tende a escolher uma delas de forma arbitrária e zerar as demais, o que nem sempre é o comportamento desejado. A **Elastic Net Regression** busca resolver essa limitação, funcionando como um meio-termo entre Lasso e Ridge, através do coeficiente $r$. Quanto mais próximo de 1, mais o modelo se aproxima da Lasso Regression; quanto mais próximo de 0, mais se aproxima da Ridge Regression.

```math

J(\theta) = MSE(\theta) + r(2 \alpha \sum^{n}_{i=1} |\theta_{i}|) + (1-r) (\frac{\alpha}{m} \sum^{n}_{i=1} \theta^{2}_{i}) = MSE(\theta) + (r)Lasso(\theta) + (1-r) Ridge(\theta)

```

Nessa fórmula, o hiperparâmetro $\alpha$ mantém o mesmo papel visto nas seções anteriores: controla a **intensidade total** da regularização. Já o coeficiente $r$ controla apenas a **proporção** entre as duas penalizações (L1 e L2) dentro dessa intensidade total.

> [!IMPORTANT]
> **Como saber o que usar: Elastic Net, Lasso, Ridge ou nenhuma regularização?** Geralmente o padrão é usar **Ridge** primeiro, já que raramente piora o desempenho do modelo. Mas se houver suspeita de que existe algum fator que não afeta o resultado (uma *feature* irrelevante), pode-se usar **Elastic Net** ou **Lasso**, que são capazes de eliminar esses pesos por completo. O Elastic Net sendo preferível quando há *features* correlacionadas entre si, e o Lasso quando isso não é um problema. Em poucos momentos, pode-se optar por não regularizar. Em resumo: **Ridge > Elastic Net > Lasso > Sem Regularização**.

A forma de implementar isso usando a biblioteca Scikit-Learn é como no código abaixo, onde o hiperparâmetro `l1_ratio` corresponde à proporção de mistura `r`:

```python
from sklearn.linear_model import ElasticNet

elastic_net = ElasticNet(alpha=0.1, l1_ratio=0.5)
elastic_net.fit(X, y)

elastic_net.predict([[1.5]])
```

As três técnicas vistas até aqui — Ridge, Lasso e Elastic Net — regularizam o modelo restringindo seus pesos. A próxima seção apresenta uma abordagem bem diferente: em vez de mexer nos pesos, o **Early Stopping** regulariza o modelo controlando **o momento em que o treinamento é interrompido**.





## Early Stopping

Como visto na seção de Learning Curves, um dos sinais de _overfitting_ é o erro de validação parar de diminuir e começar a subir, enquanto o erro de treinamento continua caindo. O _Early Stopping_ é uma técnica de regularização que atua diretamente sobre esse padrão: em vez de restringir os pesos do modelo (como Ridge, Lasso e Elastic Net), ela regulariza **interrompendo o treinamento no momento certo**, antes que o modelo comece a sofrer overfitting.

Na prática, o erro de validação raramente cai de forma perfeitamente suave — é comum que ele oscile ao longo do treinamento. Por isso, não se interrompe o treinamento assim que o erro de validação sobe pela primeira vez, já que isso poderia ser apenas uma flutuação momentânea, e não o início real do overfitting. Em vez disso, a abordagem mais comum é:

1. Salvar o modelo (e seu erro de validação) a cada iteração.
2. Continuar treinando por mais um tempo além do menor erro encontrado até então.
3. Caso um novo mínimo mais baixo seja alcançado, o modelo salvo é atualizado.
4. Ao final do treinamento, restaurar o modelo salvo com o **menor erro de validação** observado, descartando as iterações posteriores a ele — que já correspondem ao início do overfitting.

> [!NOTE]
> Apesar dos exemplos deste documento estarem no contexto de modelos lineares, o Early Stopping não é uma técnica exclusiva desse tipo de modelo — ela pode ser aplicada a **qualquer processo de treinamento iterativo**, sendo, inclusive, uma prática extremamente comum no treinamento de redes neurais.

---

As quatro técnicas apresentadas nesta seção — Ridge, Lasso, Elastic Net e Early Stopping, são formas complementares de combater o _overfitting_, cada uma atuando de uma maneira diferente sobre o processo de treinamento: as três primeiras restringindo os pesos do modelo de formas distintas, e a última controlando o momento exato em que o treinamento deve ser interrompido.









# Extra Section
Aqui vou incluir algumas referências de livros, e links interessantes para estudo, caso o tópico tanto de otimização quanto de ML interesse aos leitores:
- [FreeCodeCamp](https://www.freecodecamp.org/news/hyperparameter-optimization-techniques-machine-learning/): FreeCodeCamp é um site que contém diversos materiais gratuitos para programação, assim como extensas listas de vídeo no Youtube. Não conferi muitos materiais, mas as explicações e demonstrações para PyTorch são excelentes. O link incluso contém exemplos de bibliotecas de otimização bastante usadas na academia e na industria.
- [StatQuest](https://www.youtube.com/c/joshstarmer): Canal no YouTube dedicado ao tópico de Machine Learning e Estatística. Explicações muito bem elaboradas para pessoas com diferentes níveis de conhecimento tanto em matemática quanto em programação.
- [Téo Calvo](https://www.youtube.com/@teomewhy): Canal no YouTube brasileiro dedicado a instrução e explicação de programação com focos em diferentes linguagens.
- Hands-On Machine Learning with Scikit-Learn, Keras, and Tensorflow: Concepts, Tools, and Techniques to Build Intelligent Systems - Aurélien Géron: Livro bastante conceituado no estudo de Machine Learning, equilibrando muito bem a explicação da programação e da matemática utilizadas em cada operação. Excelente material para iniciantes da área. Base da maior parte do documento, seção referente é a 4.


# Nota
O presente documento fez uso para a melhor elaboração de algumas explicações e revisão de conteúdo e gramatical a Inteligencia Artificial Claude.
