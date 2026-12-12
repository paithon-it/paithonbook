---
titolo_ricerca: "Discesa del gradiente: derivate e ottimizzazione"
descrizione: "Come si minimizza una funzione seguendo la pendenza: derivate,
  gradiente, regola della catena e discesa del gradiente, il motore
  dell'addestramento."
---
# Analisi e ottimizzazione: derivate e discesa del gradiente

Sei su una collina avvolta da una nebbia fitta, senza una mappa, e non vedi a
un metro di distanza. Sai sempre, però, quanto è inclinato il terreno sotto i
tuoi piedi e da che parte scende. Per arrivare in basso ti basta fare un passo
in quella direzione, misurare di nuovo la pendenza e ripetere. Addestrare un
modello con la discesa del gradiente funziona allo stesso modo. La collina da
scendere è la funzione che misura *quanto il modello sbaglia*, detta **costo**
o **loss** e indicata con $\mathcal{L}$, e lo strumento che misura la pendenza
sotto i piedi è la **derivata**.

## La derivata: la pendenza istante per istante

Una **funzione** è una regola che, dato un numero in ingresso, ne restituisce
uno in uscita, e a parità di ingresso dà sempre lo stesso risultato. Sono
funzioni, ad esempio, «raddoppia il numero» e «il prezzo del biglietto per un
viaggio di un certo numero di chilometri», e lo è anche «di quanto sbaglia
questo modello, se i suoi parametri hanno certi valori».

Per disegnare una funzione si riporta l'ingresso sull'asse orizzontale e
l'uscita su quello verticale. L'insieme dei punti che si ottiene è il
**grafico** della funzione, di solito una curva che sale e scende. La derivata
risponde a una sola domanda: *se sposto l'ingresso di una quantità piccolissima
$h$, l'uscita cambia di quante volte $h$?*

`````{tab} Elementare

La posizione di un'auto cambia nel tempo, e la velocità dice quanto in fretta
cambia. Il tachimetro, quindi, mostra già una derivata: la derivata della
posizione rispetto al tempo.

Sul grafico la derivata si vede ancora meglio. Appoggia un righello alla curva
in un punto e ruotalo finché, attorno a quel punto, righello e curva si
sovrappongono: il righello segue allora la **retta tangente** alla curva. La
sua inclinazione (di quanto sale ogni volta che si avanza di un passo verso
destra) è la derivata in quel punto.

Dove la curva sale ripida anche il righello è ripido, e la derivata è grande e
positiva; dove la curva scende, il righello punta verso il basso e la derivata
è negativa. [In cima a una gobba o in fondo a una conca, dove per un istante la
curva è piatta, il righello è orizzontale e la derivata vale zero]{.pt-matita}.

`````

`````{tab} Superiore

Definiamo la derivata di $f$ nel punto $x$ come il limite del rapporto
incrementale:

$$
f'(x) = \lim_{h \to 0} \frac{f(x+h) - f(x)}{h}.
$$

La derivata misura la pendenza della retta tangente al grafico in $x$, ed è
definita solo se il limite esiste: per $|x|$ in $0$, ad esempio, non esiste.
I punti in cui $f'(x) = 0$ si dicono **stazionari** (*stationary points*) e
possono essere massimi, minimi o flessi a tangente orizzontale; in più
variabili, anche punti di sella.

Se $f$ è derivabile in un punto di minimo interno, [in quel punto $f'(x)=0$
(teorema di Fermat), e la condizione è necessaria ma non
sufficiente]{.pt-matita}. Ne segue che i candidati al minimo di una loss sono i
punti stazionari e i punti in cui la derivata non esiste, come lo zero di una
ReLU o del valore assoluto. In questi punti le librerie assegnano per
convenzione un valore compreso fra le due derivate laterali (un
sottogradiente); PyTorch, ad esempio, assegna $0$ sia alla ReLU sia al valore
assoluto, che in $0$ ha derivate laterali $-1$ e $+1$.

`````

## Le derivate che tornano di continuo

In pratica nessuno calcola la pendenza punto per punto, spostando ogni volta
l'ingresso di una quantità piccolissima. Per le funzioni che si incontrano di
solito la derivata si ricava da poche regole, che si imparano una volta e si
riusano sempre, come le tabelline. Tre famiglie di funzioni, in particolare,
compaiono ovunque nel machine learning.

`````{tab} Elementare

Le tre famiglie sono le potenze, l’esponenziale e il logaritmo. Conosci già la
prima: ne fa parte la parabola $x^2$, cioè «il numero moltiplicato per sé
stesso». È la forma dell'errore quadratico, l'errore che si minimizza quando il
modello deve prevedere un numero. Le altre due si capiscono bene con un
libretto di risparmio.

Metti cento euro su un libretto che ogni anno raddoppia il capitale. Dopo tre
anni sul libretto ci sono ottocento euro, cioè $2\times2\times2 = 2^3 = 8$
volte il capitale iniziale. Il logaritmo pone la domanda inversa: quanti
raddoppi servono per arrivare a otto volte il capitale? Ne servono tre, e si
scrive $\log_2 8 = 3$; il $2$ in basso, il fattore che si ripete, si chiama
*base* del logaritmo. Allo stesso modo un libretto che ogni anno moltiplica il
capitale per dieci passa da cento euro a centomila negli stessi tre anni, e
$\log_{10} 1000 = 3$ perché $1000$ è $10\times10\times10$.

Contando i fattori invece degli euro, il logaritmo comprime i numeri enormi.
Fra un libretto da $1000$ euro e uno da $1\,000\,000$ c'è una differenza di
novecentonovantanovemila euro, mentre fra i loro logaritmi in base dieci la
differenza è soltanto tre (in base due, misurata in raddoppi, è una decina).

Il logaritmo trasforma inoltre le moltiplicazioni in somme, perché quando si
moltiplicano due potenze della stessa base gli esponenti si sommano. Ad
esempio, tre anni di raddoppi seguiti da altri quattro moltiplicano il capitale
prima per $8$ e poi per $16$ ($128$ in tutto), mentre i raddoppi si sommano:
$3+4=7$.

Anche con i numeri piccolissimi il logaritmo è utile. Dopo mille giorni, un
libretto che ogni giorno perde metà del suo valore conserva, di ogni euro
versato, una cifra con più di trecento zeri dopo la virgola, al limite dei
numeri che un computer sa rappresentare. Un modello che moltiplica fra loro
mille probabilità di un centesimo arriva a duemila zeri, ben oltre quel
limite, e il computer arrotonda il risultato a zero. I mille logaritmi,
invece, si possono sommare: la loro somma è il logaritmo del prodotto, porta
la stessa informazione e resta un numero che il computer rappresenta senza
difficoltà.

L'esponenziale è l'inverso del logaritmo, e lo si ottiene dal libretto
cambiando una sola regola: gli interessi maturano in ogni istante invece che
una volta l'anno, sempre in proporzione alla somma che c'è già sul conto. Con
questa regola cento euro al tasso del cento per cento annuo, dopo un anno,
diventano circa $271{,}83$ invece di duecento, cioè $100$ per $e \approx
2{,}718$.

Quel simbolo indica un numero fisso, così come $\pi$ vale $3{,}14$. La curva
$e^x$ che se ne ottiene ha una proprietà particolare: in ogni punto
cresce con una velocità pari al suo valore. Sul libretto vuol dire che, con $5$
euro sul conto, gli interessi maturano al ritmo di $5$ euro l'anno, e con $10$
euro al ritmo doppio.

Fuori dal libretto l'esponenziale compare nella sigmoide e nella softmax, due
funzioni che ricevono i punteggi grezzi di un modello (numeri qualsiasi, anche
negativi) e li trasformano in probabilità comprese fra zero e uno. La sigmoide
trasforma un punteggio alla volta, e serve quando la domanda ha due sole
risposte, sì o no, che si dividono la probabilità totale. La softmax trasforma
tutti i punteggi insieme, e serve quando le alternative sono più di due e le
loro probabilità devono sommare a uno. Il logaritmo compare invece nella
cross-entropia, il costo con cui si addestrano i classificatori, di cui tratta
per esteso la {doc}`sezione sulla teoria dell'informazione
<teoria-informazione>`.

Restano le pendenze di queste funzioni, che si prendono da una tabella senza
dimostrarle, come si fa con la formula dell'area del cerchio. La pendenza di
$x^2$ è $2x$: nel punto $x=3$, ad esempio, la parabola sale con pendenza $6$.
La pendenza di $e^x$ è di nuovo $e^x$, e questa è la regola del libretto
scritta in simboli. Per questo [l'esponenziale rende i calcoli più semplici:
derivandolo, resta identico a sé stesso]{.pt-matita}.

Infine, la pendenza del logaritmo naturale, quello in base $e$, è «uno diviso
il numero a cui si è arrivati». Su un conto da $1000$ euro, quindi, un euro in
più sposta il logaritmo di un millesimo. È la compressione dei numeri enormi
vista dal lato della pendenza: più il conto è grande, meno un euro in più
cambia il suo logaritmo.

`````

`````{tab} Superiore

Le tre regole di derivazione che useremo di continuo sono:

$$
\frac{d}{dx}\,x^n = n\,x^{n-1}, \qquad
\frac{d}{dx}\,e^{x} = e^{x}, \qquad
\frac{d}{dx}\,\ln x = \frac{1}{x}.
$$

Le tre regole ricorrono perché l'errore quadratico medio è una potenza, la
sigmoide $\sigma(x)=1/(1+e^{-x})$ e la softmax sono costruite
sull'esponenziale, la log-verosimiglianza e la cross-entropia sul logaritmo.
Osserviamo che [$e^x$ coincide con la propria derivata, ed è questa proprietà a
rendere trattabili i calcoli]{.pt-matita}.

Valgono inoltre la linearità della derivata, la regola del prodotto
$(fg)'=f'g+fg'$ e quella del quoziente $(f/g)'=(f'g-fg')/g^2$. Da queste regole
discendono le due derivate che compaiono più spesso:
$\sigma'(x)=\sigma(x)\big(1-\sigma(x)\big)$ per la sigmoide e, per la softmax
$\mathbf{s}=\operatorname{softmax}(\mathbf{z})$, $\partial s_i/\partial
z_j=s_i(\delta_{ij}-s_j)$, con il delta di Kronecker che vale uno se i due
indici coincidono e zero altrimenti. Ne segue che la cross-entropia
$\mathcal{L}=-\log s_y$ ha gradiente
$\partial\mathcal{L}/\partial\mathbf{z}=\mathbf{s}-\mathbf{e}_y$, dove
$\mathbf{e}_y$ è il vettore che vale uno nella posizione della classe vera e
zero altrove.

`````

## Dal singolo numero al gradiente

Un modello reale non ha un solo parametro ma milioni, e il costo dipende da
tutti insieme. Già con due parametri il costo non è più una curva ma una
superficie: un paesaggio di colline e conche, in cui ogni punto del terreno
corrisponde a una coppia di valori dei parametri e la quota è l'errore che il
modello commette con quei valori.

Per disegnare un paesaggio su un foglio si usa il metodo delle carte
escursionistiche: lo si guarda dall'alto e si tracciano le **curve di
livello**, cioè le linee che uniscono i punti alla stessa quota. Dove le linee
sono fitte il terreno è ripido, dove sono rade è pianeggiante.

```{figure} ../figures/derivate-gradiente.svg
:name: fig-curve-di-livello
:alt: "Una superficie di loss vista dall'alto, disegnata come curve di livello concentriche attorno a un minimo. Sopra di essa il percorso della discesa del gradiente: una successione di passi che in ogni punto imbocca la direzione perpendicolare alla curva di livello, cioè quella di massima pendenza, avvicinandosi progressivamente al centro."
:width: 88%

Il paesaggio del costo visto dall'alto, come in una carta escursionistica. Ogni
anello unisce i punti in cui il costo ha lo stesso valore, e il centro è il
fondo della conca. Il **gradiente** è la freccia che in ogni punto indica la
direzione in cui il terreno sale più ripido. Si scrive con il triangolo
capovolto $\nabla$, che si legge «nabla», e nel disegno compare con il segno
meno, $-\nabla\mathcal{L}$, perché per scendere si va nel verso opposto. La
freccia taglia sempre ad angolo retto l'anello su cui si trova.
```

L'angolo retto della {numref}`fig-curve-di-livello` ha una ragione precisa.
Lungo una curva di livello la loss è costante, quindi la sua derivata nella
direzione della curva è nulla, e il gradiente non ha nessuna componente lungo
la curva. In altri termini, il passo che cambia la quota più in fretta è quello
che taglia gli anelli ad angolo retto.

Lo stesso angolo retto spiega un inconveniente che si incontra di continuo. Se
la conca, invece di essere tonda, si allunga in una valle stretta, gli anelli
diventano ovali schiacciati, e la perpendicolare a un ovale schiacciato punta
verso il fianco vicino della valle, non verso il fondo lontano. Chi scende
seguendo il gradiente procede allora a zigzag da una parete all'altra, e lungo
la valle avanza poco.

`````{tab} Elementare

Quando i parametri sono più di uno, la pendenza si misura rispetto a un
parametro alla volta. Tieni fermi tutti gli altri e misura la pendenza del
costo rispetto a quello: ottieni la **derivata parziale** (*partial
derivative*) rispetto a quel parametro. È come lasciare ferme tutte le manopole
di un mixer tranne una, per ascoltare l'effetto di quella sola. Se poi metti in
fila tutte queste pendenze ottieni il gradiente, un vettore che punta nella
direzione in cui il costo cresce più in fretta (la salita più ripida). [Per
*scendere*, basta andare nel verso opposto]{.pt-matita}. Il gradiente dice
così, manopola per manopola, di quanto conviene girarla.

Resta da chiarire rispetto a che cosa la salita sia «più ripida». Per
confrontare le direzioni bisogna fare in ciascuna un passo della stessa
lunghezza, misurata nel modo ovvio: un metro è un metro, in qualunque direzione
lo si percorra. Se però verso nord si affonda nella neve e verso est corre un
sentiero battuto, i passi non richiedono tutti la stessa fatica, e la direzione
che fa scendere di più a parità di fatica non coincide più con quella in cui il
terreno è più ripido.

In generale, se i passi si misurano tutti allo stesso modo, la direzione più
ripida è quella del gradiente; se cambia il modo di misurarli, cambia anche la
direzione. Per questo alcuni metodi di addestramento, invece di seguire il
gradiente così com'è, allungano il passo nelle direzioni in cui costa poca
fatica e lo accorciano in quelle in cui ne costa molta.

`````

`````{tab} Superiore

Sia $\mathcal{L}(\theta)$ una loss che dipende dai parametri $\theta =
(\theta_1, \dots, \theta_n)$. Il gradiente è il vettore delle sue derivate
parziali:

$$
\nabla \mathcal{L}(\theta) =
\begin{bmatrix} \dfrac{\partial \mathcal{L}}{\partial \theta_1} \\[4pt]
\vdots \\[2pt]
\dfrac{\partial \mathcal{L}}{\partial \theta_n} \end{bmatrix}
\in \mathbb{R}^n .
$$

```{admonition} Una convenzione, dichiarata una volta per tutte
:class: note
Da qui in avanti adottiamo il **layout al denominatore** (*denominator
layout*): la derivata di uno scalare rispetto a un oggetto ha sempre la stessa
forma di quell'oggetto. Ne segue che il gradiente rispetto a un vettore è un
vettore colonna. La convenzione riguarda i gradienti di scalari: per una
funzione vettoriale $\mathbf{f}:\mathbb{R}^n\to\mathbb{R}^m$ la jacobiana resta
$(\mathbf{J}_{\mathbf{f}})_{ij}=\partial f_i/\partial x_j$, di forma $m\times
n$.

Ad esempio, per una matrice di pesi $\mathbf{W}\in\mathbb{R}^{m\times n}$ che
manda un ingresso $\mathbf{a}\in\mathbb{R}^n$ in
$\mathbf{z}=\mathbf{W}\mathbf{a}\in \mathbb{R}^m$, la derivata
$\partial\mathcal{L}/\partial\mathbf{W}$ è una matrice $m\times n$ come
$\mathbf{W}$. Posto
$\boldsymbol{\delta}=\partial\mathcal{L}/\partial\mathbf{z}\in\mathbb{R}^m$, da
$z_i=\sum_j W_{ij}a_j$ segue $\partial\mathcal{L}/\partial W_{ij}=\delta_i
a_j$, cioè
$\partial\mathcal{L}/\partial\mathbf{W}=\boldsymbol{\delta}\mathbf{a}^\top$. La
convenzione decide fra $\boldsymbol{\delta}\mathbf{a}^\top$ ($m\times n$) e
$\mathbf{a}\boldsymbol{\delta}^\top$ ($n\times m$), cioè fra un aggiornamento
con le stesse dimensioni dei pesi e uno con le dimensioni sbagliate, che dai
pesi non si può nemmeno sottrarre.

La {doc}`sezione sulla backpropagation </RetiNeurali/backpropagation>` e quella
su {doc}`tensori e autograd </PyTorch/tensori>` compongono catene di derivate
con questa convenzione, e chi rifà i calcoli a mano deve poter concatenare i
fattori senza trasposte impreviste.
```

Il gradiente $\nabla\mathcal{L}$ indica la direzione di massima crescita di
$\mathcal{L}$, quindi [$-\nabla\mathcal{L}$ è la direzione di massima discesa,
cioè il verso in cui muoveremo i parametri]{.pt-matita}. Per vederlo
consideriamo la variazione di $\mathcal{L}$ nella direzione di un versore
$\mathbf{u}$, detta derivata direzionale, che vale $D_\mathbf{u}\mathcal{L} =
\nabla\mathcal{L}^\top\mathbf{u}$. Per la disuguaglianza di Cauchy–Schwarz vale
$|\nabla\mathcal{L}^\top\mathbf{u}| \le \lVert\nabla\mathcal{L}\rVert$, con
uguaglianza se e solo se $\mathbf{u}$ è parallelo a $\nabla\mathcal{L}$: la
variazione è massima quando il versore ha lo stesso verso del gradiente, minima
quando ha verso opposto.

La perpendicolarità del gradiente alle curve di livello discende invece dalla
regola della catena in più variabili. Se $\gamma(t)$ è una curva che resta su
una curva di livello, allora $\mathcal{L}(\gamma(t))$ è costante, e quindi
$\frac{d}{dt}\mathcal{L}(\gamma(t)) = \nabla\mathcal{L}^\top \gamma'(t) = 0$.
In altri termini, il gradiente è ortogonale a ogni direzione tangente
all'insieme di livello.

Si noti che questa proprietà di massima discesa vale rispetto alla norma
euclidea. Il passo di lunghezza fissata che fa scendere di più dipende da come
si misura la lunghezza di un passo, e cambiando metrica cambia anche la
direzione più ripida. Ad esempio, il metodo di Newton, che misura i passi con
la curvatura, e Adam, che riscala ogni coordinata, si possono interpretare come
discese lungo la direzione più ripida secondo un'altra metrica.

Il gradiente contiene l'informazione del primo ordine; la curvatura è invece
contenuta nella **matrice hessiana** (*Hessian matrix*)
$\mathbf{H}(\theta)\in\mathbb{R}^{n\times n}$, con
$H_{ij}=\partial^2\mathcal{L}/\partial\theta_i\partial\theta_j$, che è
simmetrica se $\mathcal{L}$ ha derivate seconde continue (teorema di Schwarz).
Gradiente e hessiana insieme danno lo sviluppo di Taylor del secondo ordine,

$$
\mathcal{L}(\theta+\mathbf{d}) = \mathcal{L}(\theta)
+ \nabla\mathcal{L}(\theta)^\top\mathbf{d}
+ \tfrac12\,\mathbf{d}^\top\mathbf{H}(\theta)\,\mathbf{d}
+ o(\lVert\mathbf{d}\rVert^2),
$$

da cui segue la condizione del secondo ordine. In un punto stazionario il
termine con il gradiente si annulla e resta quello con l'hessiana. Se
$\mathbf{H}$ è definita positiva (autovalori tutti $>0$) il punto è un minimo
locale stretto; se è definita negativa è un massimo; se ha autovalori di segni
opposti è una sella, anche quando alcuni autovalori sono nulli. Il test resta
indeciso soltanto quando gli autovalori non nulli hanno tutti lo stesso segno e
almeno uno è zero.

Gli autovalori di $\mathbf{H}$ sono le curvature della loss lungo i rispettivi
autovettori. Dove $\mathbf{H}$ è definita positiva, il rapporto fra
l'autovalore massimo e il minimo, $\kappa=\lambda_{\max}/\lambda_{\min}$, detto
numero di condizionamento, misura quanto sono schiacciati gli anelli della
{numref}`fig-curve-di-livello` ed è la causa dello zigzag nella valle stretta
{cite}`goodfellow2016deep`.

`````

## La regola della catena: il motore della backpropagation

Una rete neurale è una composizione di molte funzioni: una pila di strati,
ciascuno dei quali riceve l'uscita del precedente e la trasforma. Per sapere
come un peso del primo strato influisce sul costo finale servono quindi le
derivate delle funzioni composte, che si calcolano con la regola della catena.

```{figure} ../figures/chain-rule.svg
:name: fig-regola-catena
:alt: "In alto una catena di funzioni annidate: x entra in f, l'uscita di f entra in g, quella di g entra in h e si arriva alla loss. In basso il percorso inverso: a ogni anello è associata la sua derivata locale, f primo uguale 2, g primo uguale 3, h primo uguale 0,5, e le tre si moltiplicano fra loro dando una derivata totale di 3. Una nota chiude: ogni anello conosce solo il proprio tratto, il prodotto conosce la catena intera."
:width: 92%

La regola della catena su un esempio numerico. Le tre funzioni si chiamano $f$,
$g$ e $h$, e l'apostrofo accanto al nome (si legge «f primo») indica, come
d'abitudine, la derivata di quella funzione: $f' = 2$ vuol dire che quel tratto
di catena amplifica per due le piccole variazioni che riceve. Nessun anello sa
dove porti la catena, e conosce soltanto il proprio fattore di amplificazione;
il prodotto di questi effetti locali dà l'effetto complessivo.
```

L'ultima riga della {numref}`fig-regola-catena` riassume l'idea in una frase:
[il calcolo si può fare localmente, anello per anello, senza conoscere la
funzione intera]{.pt-matita}. Per questo il gradiente di una rete con milioni
di parametri si ottiene con una sola passata all'indietro, dall'uscita verso
l'ingresso. La procedura si chiama *backpropagation*, cioè «propagazione
all'indietro».

`````{tab} Elementare

Prendi tre ingranaggi in fila: A fa girare B, e B fa girare C. Se B gira due
volte più in fretta di A, e C una volta e mezza più in fretta di B, allora C
gira $2 \times 1{,}5 = 3$ volte più in fretta di A. Lungo la catena, quindi,
gli effetti si moltiplicano.

Il rapporto fra i giri di due ingranaggi è una derivata: chiedersi quanti giri
fa B per ogni giro di A equivale a chiedersi *se muovo un po’ l'ingresso, di
quanto si muove l'uscita?* Se al posto degli ingranaggi si mettono gli strati
di una rete, la conclusione resta la stessa: le pendenze dei singoli strati si
moltiplicano una dopo l'altra. La *backpropagation* calcola proprio questo
prodotto, strato per strato, partendo dall'uscita e risalendo verso l'ingresso.

`````

`````{tab} Superiore

Per una funzione composta $\mathcal{L} = f\big(g(w)\big)$ la regola della
catena dà

$$
\frac{d\mathcal{L}}{dw} =
\frac{df}{dg} \cdot \frac{dg}{dw},
$$

il prodotto fra la derivata della funzione esterna $f$, valutata in $g(w)$, e
quella della funzione interna $g$. In una rete profonda la catena ha un anello
per ogni strato, e le derivate si moltiplicano una dopo l'altra. La
backpropagation applica questa regola in ordine inverso, dall'uscita verso gli
ingressi, e riutilizza i fattori comuni a più cammini.

In questo modo il gradiente rispetto a milioni di parametri si calcola in
un'unica passata all'indietro, senza derivare ogni peso da capo. Il metodo
richiede però memoria, perché i valori intermedi del passaggio in avanti vanno
conservati fino alla passata all'indietro, oppure ricalcolati. L'idea è la
modalità inversa della differenziazione automatica
{cite}`linnainmaa1970taylor`, applicata alle reti da Werbos
{cite}`werbos1974beyond` e resa nota da Rumelhart, Hinton e Williams
{cite}`rumelhart1986learning`.

In più variabili, con $\mathbf{g}:\mathbb{R}^n\to\mathbb{R}^k$ e
$\mathbf{f}:\mathbb{R}^k\to\mathbb{R}^m$, la regola si scrive con le jacobiane:
$\mathbf{J}_{\mathbf{f}\circ\mathbf{g}}(\mathbf{w}) =
\mathbf{J}_{\mathbf{f}}(\mathbf{g}(\mathbf{w}))\,\mathbf{J}_{\mathbf{g}}(\mathbf{w})$,
il prodotto di una matrice $m\times k$ per una matrice $k\times n$.

In particolare, quando in fondo alla catena c'è uno scalare, posto
$\mathbf{u}=\mathbf{g}(\mathbf{w})$ si ha
$\nabla_{\mathbf{w}}\mathcal{L}=\mathbf{J}_{\mathbf{g}}^\top\nabla_{\mathbf{u}}\mathcal{L}$.
La backpropagation moltiplica quindi il vettore del gradiente per le jacobiane
trasposte, una alla volta, partendo dall'uscita, e non costruisce mai le
jacobiane intere. Per questo il costo del gradiente è un piccolo multiplo di
quello del passaggio in avanti, qualunque sia il numero di parametri, mentre
derivare peso per peso richiederebbe un passaggio in avanti per ogni peso.

`````

## La discesa del gradiente

La **discesa del gradiente** (*gradient descent*) ripete sempre lo stesso
passo: dal punto $\theta$ in cui si trova, l'algoritmo si sposta nel verso
opposto al gradiente, $\theta\leftarrow\theta-\eta\,\nabla\mathcal{L}(\theta)$,
dove il numero $\eta>0$, detto learning rate, fissa la lunghezza del passo. È
la procedura dell'escursionista nella nebbia: un passo in discesa, una nuova
misura della pendenza, un altro passo ({numref}`fig-discesa-gradiente`).

```{figure} ../figures/discesa-gradiente.svg
:name: fig-discesa-gradiente
:alt: Curva di costo a forma di scodella con quattro punti che scendono lungo il fianco verso il minimo, collegati da frecce; i passi si accorciano avvicinandosi al fondo.
:width: 85%

La funzione di costo $\mathcal{L}(\theta)$ disegnata come una scodella.
Sull'asse orizzontale c'è il parametro da regolare, che per tradizione si
indica con la lettera greca $\theta$ («theta»): è la stessa lettera che nel
prodotto scalare indicava un angolo, ma qui indica un parametro. Il piccolo
indice in basso numera i passi: $\theta_0$ è il valore di partenza, scelto a
caso prima che l'addestramento cominci, mentre $\theta^*$, con l'asterisco, è
il valore in fondo alla scodella, il migliore possibile. Dal valore di partenza
ogni passo va nel verso opposto al gradiente, e i passi si accorciano
avvicinandosi al minimo, dove la pendenza, e con essa il passo, tende a zero.
```

La scodella, però, è il caso più semplice. Appena la valle si allunga in una
direzione, la regola «vai dove è più ripido» smette di puntare verso il fondo.

```{figure} ../figures/sgd-momentum.svg
:name: fig-valle-allungata
:alt: "Curve di livello di una valle stretta e allungata, percorsa da due traiettorie. Senza momentum il percorso zigzaga da una parete all'altra e avanza poco lungo l'asse della valle. Con il momentum le oscillazioni laterali si cancellano fra loro e la traiettoria scorre diritta verso il minimo."
:width: 96%

Due modi di scendere nella stessa valle stretta. Il percorso etichettato «SGD
puro» segue l'algoritmo di base, che a ogni passo va nella direzione più ripida
in quel punto, e rimbalza da una parete all'altra. Il percorso etichettato
«SGD + momentum» tiene conto anche dei passi precedenti e scorre diritto verso
il fondo.
```

Il meccanismo della {numref}`fig-valle-allungata` si chiama **momento**
(*momentum*). Il nome viene dalla fisica e richiama una pallina che rotola, ma
il calcolo è più semplice dell'immagine. Invece di muoversi lungo la pendenza
misurata nel punto in cui si trova, l'algoritmo si muove lungo una somma pesata
delle ultime pendenze misurate, in cui ogni pendenza pesa $\beta$ volte quella
immediatamente più recente (tipicamente $\beta=0{,}9$).

In una valle stretta la pendenza ha due componenti. La prima attraversa la
valle e cambia verso a ogni passo, perché il percorso rimbalza prima contro una
parete e poi contro l'altra; la seconda scende lungo la valle e punta sempre
dalla stessa parte. [Nella somma la prima componente si compensa in buona parte
(una volta vale più uno, la volta dopo meno uno), mentre la seconda si
accumula]{.pt-matita}. Lungo la valle, dove la pendenza è sempre la stessa, il
passo diventa $1/(1-\beta)$ volte più lungo, dieci volte con $\beta=0{,}9$,
mentre di traverso si accorcia a circa la metà.

La sigla della figura, **SGD**, sta per *stochastic gradient descent*, cioè
discesa stocastica del gradiente. È la stessa discesa, con una differenza: a
ogni passo la pendenza non si calcola su tutti i dati ma su un piccolo gruppo
di esempi estratti a caso, il cosiddetto **mini-batch**. Ogni passo richiede
quindi molto meno calcolo, ma la direzione che si ottiene è una stima rumorosa
della pendenza vera. È la variante che si usa in pratica, quasi sempre insieme
al momento.

`````{tab} Elementare

Torni sulla collina nella nebbia: cammini verso il basso, e a ogni passo scegli
la direzione in cui il terreno scende. La lunghezza del passo dipende da due
cose insieme: da quanto è ripido il terreno nel punto in cui ti trovi (più è
ripido, più il passo è lungo) e da un fattore che moltiplica tutto, il
**learning rate** (tasso di apprendimento).

Delle due cose, il learning rate è l'unica che decidi tu. Un passo troppo lungo
scavalca il fondo e ti fa rimbalzare da una parete all'altra senza mai
fermarti; un passo troppo corto ti porta al fondo, ma dopo un'eternità. Per
questo regolare il learning rate è una delle decisioni più delicate per chi
addestra un modello.

`````

`````{tab} Superiore

L'aggiornamento consiste in una sola riga, ripetuta a ogni passo:

$$
\theta \leftarrow \theta - \eta \, \nabla \mathcal{L}(\theta).
$$

Qui $\theta$ sono i parametri, $\nabla\mathcal{L}(\theta)$ è il gradiente della
loss e $\eta > 0$ è il **learning rate**, che regola l'ampiezza del passo.

Nella pratica il gradiente non si calcola a ogni passo su tutti gli $m$ esempi,
ma su un mini-batch $\mathcal{B}$ di $b$ esempi estratti a caso. Se
$\mathcal{L}=\frac1m\sum_{i=1}^m\ell_i$, dove $\ell_i$ è la loss del solo
esempio $i$, allora
$\mathbf{g}=\frac{1}{b}\sum_{i\in\mathcal{B}}\nabla\ell_i(\theta)$ è uno
stimatore non distorto di $\nabla\mathcal{L}(\theta)$, con varianza che
decresce come $1/b$ (esattamente, se si estrae con reimmissione). È la discesa
stocastica del gradiente (SGD): un passo costa $b/m$ di un passo calcolato su
tutti gli esempi, ma con $\eta$ fisso il rumore impedisce alle iterate di
convergere esattamente al minimo. Per questo la teoria classica richiede passi
decrescenti, con $\sum_t\eta_t=\infty$ e $\sum_t\eta_t^2<\infty$ (Robbins e
Monro, 1951).

Il momento della valle stretta si scrive
$\mathbf{v}\leftarrow\beta\mathbf{v}+\mathbf{g}$,
$\theta\leftarrow\theta-\eta\,\mathbf{v}$, con $\beta\in[0,1)$, tipicamente
$0{,}9$. Osserviamo che $\mathbf{v}$ somma i gradienti passati con pesi
$\beta^k$, che decrescono in progressione geometrica. Sulle componenti che
cambiano segno a ogni passo i contributi si compensano in parte, e pesano in
tutto $1/(1+\beta)$, contro $1/(1-\beta)$ delle componenti di segno costante.
Adam, infine, aggiunge a questo schema un fattore di scala diverso per ogni
coordinata.

`````

## Minimi locali e globali: perché al deep learning basta così

Con un passo abbastanza corto la discesa del gradiente abbassa il costo a ogni
iterazione. Resta da capire in quale punto arriva.

```{figure} ../figures/minimi-locali-plateau-sella.svg
:name: fig-paesaggio-loss
:alt: "Profilo stilizzato di una superficie di loss percorsa da sinistra a destra: un tratto quasi orizzontale segnato come plateau, una conca poco profonda segnata come minimo locale, un tratto in cui la discesa si appiattisce per poi riprendere, segnato come sella vista di taglio, e infine la conca più profonda, il minimo globale. Una nota avverte che nei punti piatti, plateau e sella, il segnale di discesa quasi scompare."
:width: 92%

I quattro luoghi in cui la discesa del gradiente può fermarsi o rallentare, con
i nomi usati nel disegno. Un **plateau** è un altopiano, un tratto in cui il
terreno resta quasi orizzontale per una lunga distanza. Un **minimo locale** è
una conca vera, ma non la più profonda del paesaggio. Un **punto di sella** è
come il valico di un passo di montagna: lungo la cresta è il punto più basso,
lungo la strada che attraversa il passo è il più alto, quindi non è né una cima
né un fondo. Perché esista servono almeno due direzioni, e su un profilo a una
sola dimensione, come quello del disegno, se ne vede soltanto metà: il tratto
che si appiattisce e poi riprende a scendere. L'ultimo è il **minimo globale**,
il fondo più basso di tutti e l'unico che vorremmo raggiungere; nel gradiente,
però, nulla dice all'algoritmo in quale dei quattro luoghi si trova.
```

Nella {numref}`fig-paesaggio-loss` il pericolo maggiore non viene tanto dai
minimi locali quanto dalle zone piatte. In un minimo locale il gradiente è
nullo e l'ottimizzazione si ferma, e almeno questo si nota. Su un plateau o
vicino a una sella, invece, il gradiente è quasi nullo e l'addestramento
procede lentissimo: dall'esterno non c'è modo di distinguere questa situazione
da un problema difficile.

`````{tab} Elementare

Dove arrivi dipende dal paesaggio. Se è una scodella liscia, con un'unica
valle, non ci sono conche secondarie in cui restare intrappolati: da qualunque
punto tu parta, scendi verso quell'unico fondo, purché il passo non sia troppo
lungo. È il caso **convesso**, il più favorevole, anche se non sempre il più
veloce.

In una valle stretta e lunga, ad esempio, il passo deve restare corto per non
sbattere contro le pareti ripide, e con un passo così corto il fondo, lungo e
quasi piatto, si percorre molto lentamente.

In questo caso aiuta il momento, cioè la somma pesata delle pendenze, che si
può immaginare come una pallina che rotola. A ogni passo la pallina conserva
una parte della velocità che aveva, di solito nove decimi, e la parte che perde
fa da attrito. Di traverso la pallina oscilla, ma a causa dell’attrito ogni
oscillazione è più corta della precedente, sempre della stessa frazione; lungo
la valle, invece, la velocità si accumula. Se poi l’attrito è regolato bene,
quella frazione è la stessa in ogni direzione, dalla più dolce alla più ripida.

Anche in una scodella, però, la discesa può fallire in due modi. Se lontano dal
centro le pareti diventano sempre più ripide, partire troppo in alto
compromette tutto: il passo si allunga dove il terreno è più ripido, quindi il
primo balzo scavalca l'intera conca e atterra sul fianco opposto, ancora più in
alto. Da lì il balzo successivo è più lungo del primo, e ogni rimbalzo
allontana dal fondo. Se un passo sia troppo lungo dipende quindi anche dal
punto da cui si parte.

Il secondo modo è una discesa senza fondo: su una rampa che scende
all'infinito, diventando sempre meno ripida ma senza mai finire, si cammina in
eterno senza arrivare da nessuna parte.

Se invece il paesaggio è una catena montuosa piena di conche, puoi restare
intrappolato in una conca che non è la più profonda: un minimo locale, un buon
punto d'arrivo ma non il migliore. [Nei paesaggi delle reti grandi, però,
abbondano conche profonde quasi quanto la più profonda, e fermarsi in una di
loro dà ottimi risultati]{.pt-matita}.

`````

`````{tab} Superiore

Una funzione è **convessa** se il segmento che unisce due punti qualsiasi del
suo grafico non sta mai sotto il grafico; una funzione il cui grafico è una
retta è convessa, e per essa il segmento giace *sul* grafico. Per una funzione
convessa ogni minimo locale è anche globale, e la discesa non rischia di
restare intrappolata in un minimo secondario.

La convergenza della discesa del gradiente, però, richiede due ipotesi in più,
e senza di esse non vale in generale. La prima è che il gradiente sia
lipschitziano di costante $L$,
$\lVert\nabla\mathcal{L}(\theta)-\nabla\mathcal{L}(\theta')\rVert\le
L\,\lVert\theta-\theta'\rVert$, che per una funzione con derivate seconde
continue vuol dire autovalori dell'hessiana limitati da $L$ in modulo. Ne segue
il **lemma di discesa** (*descent lemma*),
$\mathcal{L}(\theta-\eta\nabla\mathcal{L})\le\mathcal{L}(\theta)
-\eta\,(1-L\eta/2)\,\lVert\nabla\mathcal{L}\rVert^2$, per cui ogni passo fisso
$\eta<2/L$ abbassa il costo a ogni iterazione. La seconda ipotesi è che il
minimo esista.

Nessuna delle due ipotesi è scontata. Ad esempio, $f(x)=x^4$ è convessa e
liscia (derivabile quante volte si vuole, senza spigoli), eppure $f''(x)=12x^2$
è illimitata: nessuna costante $L$ la maggiora, e per *ogni* $\eta$ fissato la
discesa diverge se si parte abbastanza lontano. La soglia è $|x_0| >
1/\sqrt{2\eta}$, e con $\eta=10^{-9}$ basta partire da $x_0 = 23\,000$. Anche
$f(x)=e^x$ è convessa, ma ha gradiente sempre positivo e nessun minimo, quindi
l'algoritmo continua a scendere senza convergere a nessun punto.

Anche quando le due ipotesi valgono, con un passo troppo lungo la discesa
diverge, persino su una funzione quadratica. Per
$\mathcal{L}(\theta)=(\theta-3)^2$ basta $\eta > 1$ perché ogni passo allontani
dal minimo, saltando da una parte all'altra: qui $L=2$, e la soglia è
$2/L=1$.

La velocità di convergenza dipende dal rapporto fra la curvatura massima e la
minima. Se $\mathcal{L}$ è anche $\mu$-fortemente convessa, con
$\eta=2/(L+\mu)$ a ogni passo la distanza dal minimo si moltiplica per un
fattore non superiore a $(\kappa-1)/(\kappa+1)$, dove $\kappa=L/\mu$. Per
$\kappa=100$ il fattore vale $99/101$, e nel caso peggiore servono circa $350$
passi per ridurre la distanza di un fattore mille.

Sulle funzioni quadratiche il momento converge più in fretta, come mostra una
{doc}`ricorrenza lineare </Matematica/algebra-lineare>` del secondo ordine.
Consideriamo $\mathcal{L}(\theta) = \tfrac12(\theta-\theta^*)^\top
\mathbf{H}\,(\theta-\theta^*)$, con gli autovalori di $\mathbf{H}$ in $[\mu,
L]$. In questo caso l'aggiornamento
$\mathbf{v}\leftarrow\beta\mathbf{v}+\mathbf{g}$,
$\theta\leftarrow\theta-\eta\,\mathbf{v}$ si disaccoppia lungo gli autovettori
di $\mathbf{H}$. Detta $u_t$ la componente dell'errore $\theta - \theta^*$ al
passo $t$ lungo un autovettore di autovalore $\lambda$, si ha

$$
u_{t+1} = (1 + \beta - \eta\lambda)\,u_t - \beta\,u_{t-1},
$$

che ha polinomio caratteristico $r^2 - (1+\beta-\eta\lambda)\,r + \beta$ (la
radice si indica qui con $r$, perché $\lambda$ è già l'autovalore
dell'hessiana). Il prodotto delle due radici è $\beta$, quindi, quando le
radici sono complesse coniugate, hanno entrambe modulo $\sqrt\beta$, qualunque
sia $\lambda$.

Scegliamo i parametri che rendono minimo il fattore nel caso peggiore su $[\mu,
L]$, cioè $\eta = 4/(\sqrt L+\sqrt\mu)^2$ e $\sqrt\beta =
(\sqrt\kappa-1)/(\sqrt\kappa+1)$. Con questa scelta il discriminante si annulla
in $\lambda = \mu$ e in $\lambda = L$ ed è negativo fra i due valori; di
conseguenza l'ampiezza di ciascuna componente si moltiplica a ogni passo per il
fattore $(\sqrt{\kappa}-1)/(\sqrt{\kappa}+1)$ {cite}`polyak1964some`. Per lo
stesso $\kappa$ di prima il fattore vale $9/11$, ed è questa la ragione
quantitativa per cui, nella valle stretta, la traiettoria con il momento arriva
prima. Si noti però che nei due estremi la radice è doppia, e il termine
$t\,r^t$ che le corrisponde aggiunge un fattore lineare in $t$, che il solo
modulo non vede.

Le loss del deep learning, infine, sono quasi sempre non convesse, e per esse
non c'è nessuna garanzia. Empiricamente, però, per reti molto grandi [i minimi
locali "buoni" sono tantissimi e quasi equivalenti al globale]{.pt-matita}, e
gli ostacoli veri sono più i punti di sella che i minimi locali
{cite}`dauphin2014identifying`. Per questo ci si accontenta, con ottimi
risultati, di un minimo *abbastanza buono*.

`````

## In pratica, con NumPy

Vediamo la discesa del gradiente su un esempio molto semplice. Minimizziamo
$\mathcal{L}(\theta) = (\theta - 3)^2$, la cui derivata è $2(\theta - 3)$ e il
cui minimo si trova, evidentemente, in $\theta = 3$.

```python
import numpy as np

# Costo da minimizzare: L(theta) = (theta - 3)^2, minimo in theta = 3
def grad(theta):
    return 2 * (theta - 3)          # derivata della loss

# eta è il learning rate; theta parte sul fianco della scodella
def scendi(eta, theta=-4.0, passi=20):
    for _ in range(passi):
        theta = theta - eta * grad(theta)   # un passo di discesa del gradiente
    return theta

print(round(scendi(0.1), 3))        # -> 2.919, ormai vicino al minimo 3
print(round(scendi(0.01), 3))       # -> -1.673, il passo corto non ci arriva
print(round(scendi(1.1), 3))        # -> -265.363, il passo lungo scappa via
```

L'esito dipende dal valore di `eta`, come mostrano le tre esecuzioni. Con `0.1`
la discesa si avvicina al minimo (in termini tecnici, **converge**) e in venti
passi porta $\theta$ a $2{,}919$. Con `0.01` rallenta, e dopo gli stessi venti
passi $\theta$ vale $-1{,}673$, ancora lontano dal minimo. Con `1.1`, invece,
$\theta$ **diverge**: si allontana anziché avvicinarsi, e a ogni passo salta da
una parte all'altra del minimo, sempre più lontano. Dopo venti passi vale
$-265{,}363$.

La soglia che separa le due esecuzioni che convergono da quella che diverge è
$\eta<2/L$, con $L=2$. Poiché vicino a un minimo la loss di una rete è
approssimata da una quadratica, la stessa soglia vale anche per una rete con
miliardi di pesi. Lì $L$ è la curvatura massima della loss, cioè il massimo
autovalore dell'hessiana, e la disuguaglianza è la condizione per restare in
quel minimo. Oltre la soglia, però, una rete non sempre diverge, e spesso si
sposta verso una zona più piatta.

Allo stesso modo si può misurare l'effetto del momento nella valle stretta.
Prendiamo una scodella con curvatura cento volte maggiore di traverso che per
il lungo, e contiamo i passi che servono alla discesa semplice e a quella con
il momento, ciascuna con i parametri migliori, per ridurre di mille volte la
distanza dal fondo. Poi controlliamo, su un migliaio di valori della curvatura
compresi fra il minimo e il massimo, di quanto si accorciano le oscillazioni a
ogni passo.

```python
import numpy as np
# una valle stretta: curvatura 1 lungo la valle e 100 di traverso
mu, L = 1.0, 100.0
kappa = L / mu
H = np.diag([mu, L])                    # l'hessiana; il minimo è nell'origine

eta_gd = 2 / (L + mu)                   # il passo migliore della discesa semplice
eta = 4 / (np.sqrt(L) + np.sqrt(mu)) ** 2
beta = ((np.sqrt(kappa) - 1) / (np.sqrt(kappa) + 1)) ** 2


def passi(eta, beta, partenza=(1.0, 1.0), soglia=1e-3, massimo=10_000):
    """Quanti passi perché la distanza dal minimo scenda sotto soglia."""
    theta, v = np.array(partenza), np.zeros(2)
    d0 = np.linalg.norm(theta)
    for t in range(1, massimo + 1):
        v = beta * v + H @ theta        # il gradiente di theta^T H theta / 2
        theta = theta - eta * v
        if np.linalg.norm(theta) < soglia * d0:
            return t
    return None


print(f"discesa semplice: fattore {(kappa - 1) / (kappa + 1):.4f}, "
      f"passi per dividere la distanza per mille: {passi(eta_gd, 0.0)}")
moduli = [np.abs(np.roots([1, -(1 + beta - eta * lam), beta])).max()
          for lam in np.linspace(mu, L, 1001)]
print(f"momento: accorciamento per passo fra {min(moduli):.4f} e "
      f"{max(moduli):.4f}, radice di beta {np.sqrt(beta):.4f}, "
      f"passi: {passi(eta, beta)}")
solo_fattore = int(np.ceil(np.log(1000) / -np.log(np.sqrt(beta))))
print(f"passi che chiederebbe il solo fattore: {solo_fattore}")
```

```text
discesa semplice: fattore 0.9802, passi per dividere la distanza per mille: 346
momento: accorciamento per passo fra 0.8182 e 0.8182, radice di beta 0.8182, passi: 56
passi che chiederebbe il solo fattore: 35
```

La discesa semplice riduce a ogni passo la distanza di un cinquantesimo, e
impiega $346$ passi. Con il momento, invece, le oscillazioni si accorciano a
ogni passo dello stesso fattore, $9/11 \approx 0{,}8182$, qualunque sia la
curvatura, dalla minima alla massima. [I passi scendono così a $56$, più di sei
volte meno della discesa semplice]{.pt-matita}. Si noti che sono più dei $35$
che quel fattore da solo farebbe prevedere, perché nelle due direzioni estreme
l’accorciamento parte in ritardo.

`````{tab} Elementare
```{admonition} Da ricordare
:class: important
- La derivata misura la pendenza: di quanto cambia l'uscita se sposto di poco
  l'ingresso, così come il tachimetro dice quanto in fretta cambia la
  posizione. Dove la curva è piatta (in cima a una gobba, in fondo a una conca)
  la derivata vale zero.
- Il gradiente mette in fila le pendenze del costo rispetto a ciascun parametro
  preso da solo, una manopola alla volta. Indica la direzione in cui il costo
  cresce più in fretta, e per scendere si va nel verso opposto.
- La discesa del gradiente procede come l'escursionista nella nebbia: un passo
  verso il basso, una nuova misura della pendenza, un altro passo. Il passo è
  tanto più lungo quanto più il terreno è ripido, moltiplicato per un fattore
  che si chiama learning rate. Scegliere il learning rate è delicato: se è
  troppo alto si rimbalza da una parete all'altra, se è troppo basso si arriva
  dopo un'eternità.
- Il logaritmo conta i fattori invece degli euro: trasforma i prodotti in somme
  e comprime i numeri enormi. L'esponenziale cresce in ogni punto quanto vale,
  e derivandolo resta identico a sé stesso; compare nella sigmoide e nella
  softmax, mentre il logaritmo compare nella cross-entropia.
- La regola della catena moltiplica fra loro le pendenze, anello per anello,
  come negli ingranaggi che si trascinano l'un l'altro: è così che la
  correzione risale dall'uscita fino ai primi strati (la *backpropagation*).
- In pratica la pendenza si calcola su un piccolo gruppo di esempi estratti a
  caso (la discesa stocastica, SGD). Il momento somma le ultime pendenze con
  pesi che decrescono: i rimbalzi di traverso si compensano in buona parte,
  mentre l'avanzamento lungo la valle si accumula.
- Il paesaggio di una rete profonda non è una scodella liscia ma una catena
  montuosa: non c'è garanzia di arrivare al fondo più basso, e in pratica una
  conca abbastanza profonda basta quasi sempre.
```
`````

`````{tab} Superiore
```{admonition} Da ricordare
:class: important
- La derivata misura la pendenza: di quanto cambia l'uscita per una piccola
  variazione dell'ingresso, ed è nulla nei punti stazionari.
- Il gradiente $\nabla\mathcal{L}$ è il vettore delle derivate parziali: indica
  la direzione di massima crescita del costo, e la discesa procede nel verso
  opposto.
- La discesa del gradiente aggiorna i parametri con $\theta \leftarrow \theta -
  \eta\,\nabla\mathcal{L}(\theta)$, dove il learning rate $\eta$ regola
  l'ampiezza del passo. Con un gradiente lipschitziano di costante $L$ e un
  minimo che esiste, ogni $\eta<2/L$ abbassa il costo a ogni passo, e oltre
  quella soglia la discesa su una quadratica di curvatura $L$ diverge. Su un
  mini-batch di $b$ esempi il gradiente è uno stimatore non distorto di quello
  vero, con varianza che decresce come $1/b$.
- La regola della catena propaga le derivate lungo gli strati, ed è il
  principio su cui si fonda la *backpropagation*.
- Nel deep learning la loss non è convessa, ma un minimo "abbastanza buono"
  basta quasi sempre.
```
`````

Derivate, gradiente e lunghezza del passo bastano per scendere in un paesaggio
noto e, sotto ipotesi precise, per fermarsi in un punto stazionario. Il costo
di un modello, però, si calcola su esempi che sono un campione dei casi
possibili, e il gradiente di un mini-batch è già una media campionaria, una
stima con il suo errore. Per stabilire quanto fidarsi di quella stima, e del
modello che ne risulta, serve il linguaggio della
{doc}`probabilità <probabilita-statistica>`.
