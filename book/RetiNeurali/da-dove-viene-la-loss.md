---
titolo_ricerca: "Funzione di perdita: da dove vengono MSE e cross-entropia"
descrizione: "Da dove nascono le funzioni di perdita più usate: la rete dichiara
  una distribuzione e la verosimiglianza ne ricava errore quadratico e
  cross-entropia."
---
# Da dove viene la loss

Perché l'errore di una rete si misura spesso elevando al quadrato la differenza
fra previsione e risposta, e non con la semplice differenza? I minimi quadrati
hanno una seconda lettura, oltre a quella geometrica di {doc}`Ortogonalità e
proiezioni </Matematica/ortogonalita-proiezioni>`, dove la soluzione è un'ombra
proiettata su un sottospazio. Gauss arrivò ai quadrati percorrendo una strada
che oggi si segue nel verso contrario. Nel *Theoria motus* del 1809 si chiese
quale legge degli errori rendesse la media aritmetica il valore più probabile di
una serie di misure: la risposta fu la curva a campana, e la somma dei quadrati
ne discendeva come conseguenza. Oggi si parte dall'altro capo: si sceglie la
campana, da essa si ricavano i quadrati, e la media ne esce come risultato.

Il cambio di verso ha una conseguenza pratica. La strada che scende dalla
distribuzione alla loss si può percorrere con qualunque distribuzione, non
soltanto con la campana, e diventa quindi una procedura: con essa la loss di un
problema nuovo si ricava, invece di cercarla a occhio fra quelle già viste. La
procedura richiede la verosimiglianza, la log-verosimiglianza negativa e il
passaggio che le collega alla rete: la rete restituisce i parametri di una
distribuzione sull'uscita, al posto di un valore singolo.

## La rete dichiara una distribuzione

Finora la rete ha dato come risposta un valore singolo (questa casa vale
$210.000$ euro) oppure, con la softmax, una percentuale per ogni classe. Ora
risponde sempre in questo secondo modo: riceve l'ingresso $\mathbf{x}$ e
restituisce i parametri $\boldsymbol{\lambda}$ di una distribuzione di
probabilità $p(y \mid \boldsymbol{\lambda})$ sulle risposte possibili $y$. I
parametri sono i numeri che fissano la distribuzione: per una campana, la
posizione del centro e la larghezza. La sbarra verticale si legge «dato», e
$\boldsymbol{\lambda}$ è in grassetto perché di solito ha più di una componente.
L'insieme delle risposte su cui la distribuzione è definita si chiama
**dominio** della distribuzione.

Il valore singolo non va perso: quando serve, lo si recupera prendendo il punto
in cui la distribuzione dichiarata è più alta. In più [si ottiene tutto il
resto della dichiarazione, cioè quanto la rete ritiene probabile ciascuna delle
altre risposte]{.pt-matita}.

## La ricetta in quattro mosse

La procedura si svolge in quattro mosse, ciascuna con il suo nome.

- **la famiglia**: si sceglie una famiglia di distribuzioni definita sul
  dominio delle risposte (la gaussiana se la risposta è un numero reale
  qualunque, la Bernoulli se è un sì o un no, la categorica se è una fra $K$
  classi);
- **la consegna alla rete**: i parametri della distribuzione scelta diventano
  l'uscita della rete, $\boldsymbol{\lambda} = f_\theta(\mathbf{x})$;
- **la verosimiglianza**: si cercano i pesi $\theta$ che rendono massima la
  probabilità congiunta delle risposte osservate nei dati di addestramento,
  cioè la probabilità di osservarle tutte insieme;
- **il segno e il logaritmo**: il logaritmo trasforma il prodotto delle
  probabilità in una somma, più facile da calcolare, e il segno meno trasforma
  il massimo in un minimo; ne risulta la loss $\mathcal{L}(\theta)$ da
  minimizzare.

Questa presentazione, che fa della loss il risultato di una procedura, è di
Prince {cite}`prince2023understanding`.

`````{tab} Elementare

C'è un gioco che si fa con dieci gettoni e dura cento turni. A ogni turno
bisogna prevedere un esito, sempre dello stesso tipo (il numero di panini
venduti, oppure se pioverà, oppure quale di cinque squadre vincerà), e tu, prima
di sapere com'è andata, non scegli una risposta sola: distribuisci i gettoni
sulle risposte possibili. Poi si scopre la risposta giusta, e vinci la frazione
dei dieci gettoni che avevi messo su di essa: tre gettoni su dieci valgono 0,3,
dieci su dieci valgono 1.

Il gioco ha quattro regole, una per ciascuna mossa della procedura. La prima,
la famiglia, consiste nel disegnare il tavolo. Per un sì o un no bastano due
caselle, per cinque squadre ne servono cinque. Per un numero qualunque le
caselle non ci sono: c'è un lungo righello, e i dieci gettoni vanno sbriciolati
in sabbia e sparsi lungo di esso. Un singolo punto, che non ha larghezza, non
raccoglie nemmeno un granello: quello che conta è quanto è alto lo strato in
quel punto, cioè quanti gettoni ci sono per centimetro. Questa altezza può
superare di molto il dieci: ad esempio, dieci gettoni concentrati in un
millimetro fanno cento gettoni per centimetro.

La seconda regola, la consegna alla rete, dice che non sei tu a distribuire i
gettoni: li distribuisce la rete, dopo aver guardato l'indizio del turno, cioè
il suo ingresso. Se cambia l'indizio, cambia anche il modo in cui i gettoni
finiscono sul tavolo.

La terza regola fissa il punteggio. I cento turni contano come cento scommesse
che devono riuscire tutte insieme, e il punteggio è il prodotto delle cento
vincite: la probabilità che la rete, con i suoi gettoni, assegna a tutte le
risposte uscite prese insieme. Questo prodotto è la
**verosimiglianza**, la grandezza che nella {doc}`sezione su probabilità e
statistica </Matematica/probabilita-statistica>` diceva quanto fosse probabile
ottenere sette teste su dieci lanci di una moneta.

Basta quindi un solo turno con zero gettoni sulla risposta uscita perché il
prodotto valga zero, e la partita è persa. Le vincite, poi, si possono
moltiplicare fra loro, come le probabilità di eventi che non si influenzano a
vicenda, solo se ogni turno conta per sé: noto l'indizio, sapere com'è andata
ieri non deve aiutare a prevedere oggi. Se i turni sono giorni di fila, come con
la pioggia, spesso non è vero. Il tavolo, inoltre, resta sempre lo stesso:
cambiano l'indizio e la posizione dei gettoni, non la regola con cui la rete li
distribuisce.

La quarta regola, il segno e il logaritmo, serve a semplificare il calcolo.
Cento vincite minori di uno, moltiplicate fra loro, danno un numero minuscolo:
il prodotto di cento fattori uguali a 0,5 ha trenta zeri dopo la virgola, e
quello di diecimila fattori uguali a 0,5 (la dimensione di un insieme di dati
modesto) ne ha più di tremila. Sono troppi anche per il computer, che a quel
punto confonde il risultato con lo zero.

Per questo si passa ai logaritmi. Il logaritmo in base dieci conta gli zeri: il
logaritmo di 1000 è 3, quello di 100 è 2, e quello del prodotto 1000 per 100,
che è 100 000, vale 5, cioè 3 più 2. [Il prodotto è diventato una somma, e chi
vinceva prima vince ancora, perché il logaritmo conserva l'ordine dei
numeri]{.pt-matita}.

Sotto l'uno il logaritmo diventa negativo: quello di 1 è zero, quello di 0,1 è
meno uno, quello di 0,01 è meno due. Cambiando il segno, ogni turno diventa una
multa: zero se avevi messo tutti i gettoni sulla risposta uscita, un gradino se
su di essa c'era un decimo dei gettoni, due gradini se ce n'era un centesimo.
La somma delle multe, che la rete deve rendere il più piccola possibile, è la
**log-verosimiglianza negativa**, che nel codice si indica con la sigla inglese
NLL (*negative log-likelihood*).

Il gioco ha infine un vincolo, uno solo, senza il quale non funzionerebbe: i
gettoni sono dieci e non uno di più, quindi per metterne di più su una risposta
bisogna toglierli a un'altra. Altrimenti basterebbe coprire di gettoni tutto il
tavolo per vincere sempre.

`````

`````{tab} Superiore

Sia $\mathcal{D}=\{(\mathbf{x}^{(i)}, y^{(i)})\}_{i=1}^{m}$ l'insieme di
addestramento. Scelta una famiglia $p(y \mid \boldsymbol{\lambda})$ definita
sul dominio di $y$ e posto
$\boldsymbol{\lambda}^{(i)} = f_\theta(\mathbf{x}^{(i)})$, la verosimiglianza
dei parametri della rete è

$$
p(\mathcal{D} \mid \theta) = \prod_{i=1}^{m}
p\big(y^{(i)} \mid f_\theta(\mathbf{x}^{(i)})\big) .
$$

Questa formula contiene due ipotesi, nessuna delle quali è scontata. La prima è
che la famiglia sia la stessa per ogni esempio, e che da un esempio all'altro
cambino soltanto i parametri. La seconda è che le risposte siano
**condizionatamente indipendenti** dati gli ingressi: noto $\mathbf{x}^{(i)}$,
conoscere la risposta dell'esempio $j$ non aggiunge informazione su quella
dell'esempio $i$. Su dati raccolti in serie, come le misure consecutive dello
stesso sensore o le parole della stessa frase, la seconda ipotesi è quasi sempre
falsa; ne risente soprattutto la stima dell'incertezza, e meno quella del
centro.

[Poiché il logaritmo è strettamente crescente, non sposta il punto di massimo,
e il segno meno trasforma il massimo in un minimo]{.pt-matita}:

$$
\mathcal{L}(\theta) = -\sum_{i=1}^{m}
\log p\big(y^{(i)} \mid f_\theta(\mathbf{x}^{(i)})\big) ,
\qquad
\hat\theta = \arg\max_{\theta} p(\mathcal{D} \mid \theta)
= \arg\min_{\theta} \mathcal{L}(\theta) .
$$

Questa somma è la **log-verosimiglianza negativa** (*negative log-likelihood*),
cioè la loss. Divisa per $m$, diventa la media vista nella {doc}`sezione
sull'apprendimento supervisionato
</MachineLearning/apprendimento-supervisionato>`. Il punto di minimo non
cambia, e per addestrare si usa la media perché rende il passo indipendente dal
numero degli esempi. Il passaggio al logaritmo ha poi un vantaggio numerico e
uno concettuale. Sul piano numerico, si sommano logaritmi invece di
moltiplicare $m$ numeri minori di uno, il cui prodotto in virgola mobile
finirebbe a zero. Sul piano concettuale, ogni esempio contribuisce con un
proprio addendo, il costo $\ell$ di una singola predizione.

A rendere il problema non banale è un vincolo, la **normalizzazione**: per ogni
$\boldsymbol{\lambda}$ vale $\sum_y p(y \mid \boldsymbol{\lambda}) = 1$, oppure
$\int p(y \mid \boldsymbol{\lambda})\,\mathrm{d}y = 1$ nel caso continuo.
Alzare la probabilità di una risposta obbliga ad abbassarla altrove. Senza
questo vincolo il criterio si potrebbe soddisfare dichiarando probabilissima
ogni risposta.

Nel caso continuo $p$ è una densità e non una probabilità, e può superare $1$.
Ne segue che $-\log p$ può essere negativa, e che il suo valore dipende
dall'unità di misura scelta per $y$: passare dai metri ai centimetri sposta la
loss di una costante additiva. Per questo sono confrontabili le differenze fra
due modelli valutati sugli stessi dati, non il valore della loss preso
isolatamente.

`````

## Il pagamento: le loss che già si usano escono da qui

Una procedura si giudica dai risultati che dà sui casi noti. Qui i casi noti
sono le due loss che la {doc}`backpropagation </RetiNeurali/backpropagation>`
userà: l'errore quadratico per la regressione e la cross-entropia per la
classificazione. [La stessa procedura le produce entrambe, e per passare
dall'una all'altra si cambia la famiglia e, con essa, la funzione sull'ultimo
strato]{.pt-matita}.

### Un numero reale: la gaussiana dà l'errore quadratico

`````{tab} Elementare

Qui il tavolo è il righello, e sul righello la sabbia si sparge con uno stampo
fisso, che ha sempre la stessa larghezza: la campana. Alla rete resta da
decidere soltanto dove mettere il centro. Se la risposta fosse una probabilità,
compresa fra 0 e 1, il centro scelto dalla rete dovrebbe restare dentro quei
limiti; sul righello, al contrario, il centro può cadere in qualunque punto, e
qualunque numero la rete produca va bene così com'è.

Adesso guarda quale multa ne risulta. Lo strato di sabbia è più spesso al
centro e si assottiglia man mano che ci si allontana, secondo una regola
precisa. A un passo dal centro lo spessore è stato diviso una volta per un
numero fisso, che dipende dalla larghezza dello stampo; a due passi è stato
diviso quattro volte di fila per lo stesso numero, a tre passi nove volte. Il
numero delle divisioni coincide con la distanza al quadrato. Il logaritmo
cambiato di segno conta quante volte lo spessore è stato diviso, scendendo dal
centro, così come il logaritmo di 1000 conta i tre fattori 10 di cui è fatto.
Questa parte della multa è quindi la distanza al quadrato, misurata in una
scala che dipende soltanto dalla larghezza dello stampo.

La multa contiene anche una parte fissa, che resta perfino quando si centra in
pieno, e dipende soltanto da quanto è alto lo strato al centro. Più la campana è
larga, più il centro è basso e più questa parte pesa; se la campana è molto
stretta, la parte fissa scende sotto lo zero. Lo stampo però non cambia mai
larghezza, quindi la parte fissa e la scala sono le stesse a ogni turno e per
ogni rete.

Di conseguenza, confrontare due reti in base alle loro multe totali equivale a
confrontarle in base alla somma delle distanze al quadrato. In altri termini,
[chi minimizza l'errore quadratico sta giocando a questo gioco con la campana,
che lo sappia o no]{.pt-matita}. Il quadrato nasce dalla forma dello stampo, e
la punizione più severa degli errori grandi ne discende.

Dove conviene mettere, allora, il centro? Supponiamo che in tre giornate con lo
stesso indizio (ad esempio tre lunedì di sole) i panini venduti siano stati
$10$, $10$ e $40$. Con il centro a $20$, che è la media, le distanze al
quadrato sommate sui tre turni fanno $10^2 + 10^2 + 20^2 = 600$; con il centro
a $10$ fanno $0 + 0 + 30^2 = 900$. Spostando il centro di poco attorno alla
media il risultato peggiora in tutti e due i versi (a $15$ e a $25$ si paga
$675$), e nessun punto fa meglio della media. Nessuna rete può eliminare la
multa che resta anche lì, cioè i $600$ del centro migliore: davanti allo stesso
indizio una rete deve dare lo stesso centro, mentre le tre giornate sono
diverse fra loro.

Con una multa diversa, il centro migliore è un altro. Se la multa è la distanza
senza quadrato (anch'essa viene da uno stampo, più appuntito della campana), il
centro a $10$ dà una multa di $0 + 0 + 30 = 30$ e quello a $20$ una multa di
$10 + 10 + 20 = 40$: vince il valore che sta in mezzo alle tre risposte messe in
ordine, cioè la mediana. Se la multa è del tipo tutto o niente, con un premio
solo quando si indovina il numero esatto (lo stampo mette quasi tutti i gettoni
su un numero e sparge i pochi rimasti, in parti uguali, sugli altri), il centro
a $10$ indovina due giornate su tre e quello a $20$ nessuna. Vince allora il
valore più frequente, la moda, che qui ha senso perché i panini si contano e lo
stesso numero può ripetersi. (In questo esempio mediana e moda cadono per caso
sullo stesso $10$.)

Si noti che il centro migliore per l'errore quadratico, $20$ panini, non si è
visto in nessuna delle tre giornate: la media può non somigliare a nessuno dei
casi da cui è calcolata. Per i panini questo non è un problema, mentre lo
diventa quando la risposta è un disegno. Chi prova a disegnare come finirà una
scena che può finire in molti modi disegna la media di tutti i finali, cioè una
foto sfocata, come racconta la {doc}`sezione sul predire nello spazio delle
idee </WorldModels/jepa>`.

Si vede subito anche in quali casi il quadrato è la scelta sbagliata. Se ogni
tanto capita un turno anomalo, con un numero lontanissimo da tutti gli altri,
quel turno basta da solo ad attirare il centro verso di sé, perché la multa
cresce col quadrato e una distanza doppia pesa quattro volte tanto. Il $40$
delle tre giornate ha fatto proprio questo, e ha spostato il centro da $10$ a
$20$.

Un altro caso riguarda la forma della campana. Se i panini venduti sono sempre
o pochissimi o moltissimi, e quasi mai una via di mezzo, un mucchio solo, per
quanto ben centrato, mette la maggior parte dei gettoni nella zona in cui non
succede mai niente. La campana è simmetrica e ha una sola gobba: dove i dati ne
hanno due, il tavolo è disegnato male, e nessuna scelta del centro può
rimediare.

`````

`````{tab} Superiore

Per $y \in \mathbb{R}$ la famiglia naturale è la gaussiana
$\mathcal{N}(\mu, \sigma^2)$, introdotta nella {doc}`sezione su probabilità e
statistica </Matematica/probabilita-statistica>`, con densità

$$
p(y \mid \mu, \sigma^2) = \frac{1}{\sqrt{2\pi\sigma^2}}\,
\exp\!\left(-\frac{(y-\mu)^2}{2\sigma^2}\right) .
$$

La rete predice soltanto il centro, $\mu^{(i)} = f_\theta(\mathbf{x}^{(i)})$,
mentre $\sigma^2$ resta una costante non appresa. Il dominio del parametro
$\mu$ è l'intera retta reale, e sull'uscita non serve alcuna funzione di
schiacciamento: per questo, in regressione, l'ultimo strato è lineare. Passando
al logaritmo cambiato di segno si ottiene

$$
\mathcal{L}(\theta) = \sum_{i=1}^{m}
\left[\frac{1}{2}\log\!\big(2\pi\sigma^2\big)
+ \frac{\big(y^{(i)} - f_\theta(\mathbf{x}^{(i)})\big)^2}{2\sigma^2}\right] .
$$

Il primo addendo non dipende da $\theta$ e il denominatore $2\sigma^2$ è una
costante positiva: nessuno dei due sposta il punto di minimo. Resta da
minimizzare $\sum_i (y^{(i)} - \hat y^{(i)})^2$, la somma dei quadrati dei
residui. In altri termini, [i minimi quadrati sono la log-verosimiglianza
negativa di una gaussiana a varianza fissa]{.pt-matita}. Gaussianità,
indipendenza condizionata e varianza costante sono dunque le ipotesi sotto cui
la somma dei quadrati fornisce la stima di massima verosimiglianza.


Tuttavia, per giustificare la somma dei quadrati ne servono meno. Con qualunque
distribuzione a varianza finita, il minimo dell'errore quadratico atteso è la
media condizionata $\mathbb{E}[y \mid \mathbf{x}]$. Su un modello lineare,
inoltre, basta che gli errori, cioè gli scarti delle risposte dalla relazione
lineare vera, abbiano media nulla e varianza costante e siano incorrelati
perché la somma dei quadrati dia la migliore fra le stime lineari non distorte
(è il teorema di Gauss-Markov). La gaussianità serve ad altro: a
fare della somma dei quadrati la migliore fra tutte le stime non distorte,
lineari o no, e a dare agli intervalli la loro forma esatta. Non serve a
centrare la media.

Che il minimo sia la media condizionata è uno dei primi risultati della teoria
statistica della decisione {cite}`hastie2009elements`, e si dimostra in una
riga. Fissato $\mathbf{x}$, per ogni previsione costante $c$ vale

$$
\mathbb{E}\big[(y-c)^2 \mid \mathbf{x}\big]
= \mathrm{Var}(y \mid \mathbf{x}) + \big(\mathbb{E}[y \mid \mathbf{x}] - c\big)^2 ,
$$

perché, sviluppando il quadrato attorno a $\mathbb{E}[y \mid \mathbf{x}]$, il
doppio prodotto ha media condizionata nulla. Il primo addendo non dipende da
$c$, mentre il secondo si annulla solo per $c = \mathbb{E}[y \mid \mathbf{x}]$.
Il rischio di una funzione $f$ è la media su $\mathbf{x}$ di questi rischi
condizionati, e mediando la stessa identità si ottiene

$$
\mathbb{E}\big[(y - f(\mathbf{x}))^2\big]
= \mathbb{E}_{\mathbf{x}}\big[\mathrm{Var}(y \mid \mathbf{x})\big]
+ \mathbb{E}_{\mathbf{x}}\big[(f^*(\mathbf{x}) - f(\mathbf{x}))^2\big],
\qquad f^*(\mathbf{x}) = \mathbb{E}[y \mid \mathbf{x}] .
$$

Fra tutte le funzioni il rischio è minimo per $f^*$, e l'errore che resta è la
varianza condizionata, che nessun modello può eliminare con quegli ingressi.
Una rete di capacità finita, che in generale non contiene $f^*$, raggiunge il
minimo del rischio nella funzione della sua famiglia più vicina a $f^*$ in
media quadratica. Per un'uscita vettoriale il calcolo vale componente per
componente.

In generale, se cambia la perdita cambia anche il funzionale che si stima.
L'errore assoluto porta a una mediana condizionata, che esiste sempre ma può
non essere unica; perché il rischio da minimizzare sia finito occorre che
$\mathbb{E}[|y|\mid\mathbf{x}]<\infty$. Quando $y$ assume valori in un insieme
discreto (le classi della Bernoulli e della categorica, oppure un conteggio),
la perdita 0-1 porta alla moda, cioè alla classe più probabile, che definisce
il classificatore di Bayes. Per una $y$ continua la perdita 0-1 esatta non
seleziona alcun valore, perché ogni valore singolo ha probabilità nulla.

La log-verosimiglianza negativa di Bernoulli e categorica, a differenza di
queste perdite, non sceglie un valore. Se $q$ è la distribuzione che il modello
dichiara per un certo $\mathbf{x}$ e $P_{\mathbf{x}}$ quella vera di $y$ dato
$\mathbf{x}$, si ha

$$
\mathbb{E}_{y \sim P_{\mathbf{x}}}\big[-\log q(y)\big]
= H(P_{\mathbf{x}}) + D_{KL}(P_{\mathbf{x}}\,\|\,q) ,
$$

che è minima solo per $q = P_{\mathbf{x}}$. La log-verosimiglianza negativa
stima quindi la distribuzione intera, ed è una {doc}`regola di punteggio
propria </MachineLearning/metriche>`.

Che il predittore ottimo sia la media condizionata ha una conseguenza, che
ritorna nei {doc}`limiti del VAE </ModelliLatenti/il-salto-probabilistico>` e
nella {doc}`predizione video </WorldModels/jepa>`. Quando, per lo stesso
$\mathbf{x}$, il futuro può evolvere in modi molto diversi, il predittore
ottimo in senso quadratico ne restituisce la media, che può non somigliare a
nessuno di essi.

I casi in cui il metodo fallisce si ricavano dalle ipotesi, una per una. Se la
distribuzione condizionata vera ha code più pesanti di una gaussiana, un
singolo valore anomalo entra nella somma con il suo quadrato e sposta la stima.
Il rimedio è cambiare famiglia: la scelta usuale è la distribuzione di Laplace,
che dà l'errore assoluto e stima la mediana invece della media. Se la
distribuzione condizionata è multimodale, nessuna scelta di $\mu$ risolve il
problema, e occorre una famiglia di uscita con più mode, come una
{doc}`mistura di gaussiane </MachineLearning/riduzione-clustering>`. Se infine
la varianza
cambia con l'ingresso, il rimedio è la regressione eteroschedastica, che la
procedura produce modificando una sola mossa, la seconda, cioè la consegna alla
rete.

`````

### Una risposta fra tante: Bernoulli e categorica danno la cross-entropia

Quando le risposte possibili formano un elenco finito, quell'elenco è il dominio
della distribuzione, e le famiglie definite su di esso sono la Bernoulli, con
due esiti, e la categorica, con $K$ esiti. Rispetto alla regressione cambiano la
famiglia e la funzione sull'ultimo strato, mentre il resto della procedura resta
lo stesso.

`````{tab} Elementare

Adesso il tavolo ha delle caselle, e i gettoni vanno messi dentro di esse: due
se la domanda è «piove sì o no», cinque se è «quale squadra vince».

Qui si presenta un problema pratico che con la campana non c'era. All'interno,
la rete produce punteggi grezzi, cioè numeri che possono assumere qualunque
valore, anche $-4$ o $37$. I gettoni però sono dieci e devono stare tutti sul
tavolo: nessuna casella può riceverne un numero negativo, e la somma deve fare
esattamente dieci. Serve quindi un passaggio che prenda i punteggi grezzi e li
trasformi in una distribuzione valida. Con due caselle questo passaggio è la
sigmoide, con molte è la softmax: sono le funzioni che la {doc}`sezione sulle
funzioni di attivazione </RetiNeurali/funzioni-attivazione>` mette in fondo a un
classificatore. Ora si vede perché stanno lì: [sono il modo più usato di rendere
valida una distribuzione di gettoni]{.pt-matita}.

Questo passaggio si fa una volta sola: chi lo ripete applica la stessa
trasformazione a gettoni già distribuiti, e il tavolo che ne risulta non è più
quello voluto.

Il calcolo della multa, qui, è immediato. Alla fine del turno esce una casella,
e la multa dipende solo da quanti gettoni c'erano dentro: è nulla se ne avevi
messi dieci, altissima se ne avevi messi quasi zero. Il suo nome tecnico è
**cross-entropia** (*cross-entropy*), e con essa la rete paga una sicurezza
sbagliata molto più cara dell'incertezza.

Ad esempio, se la rete dichiara novantanove su cento per una casella ed esce
l'altra, sulla risposta giusta resta un centesimo dei gettoni, cioè due gradini
di multa. Dichiarare cinquanta e cinquanta costa poco meno di un terzo di
gradino, quasi sette volte meno, ma lo si paga sempre, anche quando si
indovina. Dichiarare cento su cento e sbagliare, infine, dà una multa senza
limite: è il turno a zero gettoni che fa perdere la partita.

Il vincolo dei dieci gettoni impedisce la furbizia più ovvia. Se si potessero
riempire tutte le caselle, la strategia migliore sarebbe mettere molti gettoni
dappertutto e non sbagliare mai. In realtà ogni gettone in più su una casella è
tolto a un'altra, quindi dichiarare significa sempre esporsi.

`````

`````{tab} Superiore

Per $y \in \{0,1\}$ la famiglia è la Bernoulli, che ha un solo parametro, la
probabilità della classe $1$. Questo parametro coincide con la predizione,
$\hat y \in [0,1]$, e si ha

$$
p(y \mid \hat y) = \hat y^{\,y}\,(1-\hat y)^{1-y} .
$$

Il dominio del parametro è $[0,1]$, mentre l'uscita grezza della rete assume
valori su tutto $\mathbb{R}$: per questo la si fa passare per la sigmoide,
$\hat y = \sigma(z)$ con $z = f_\theta(\mathbf{x})$. La log-verosimiglianza
negativa è

$$
\mathcal{L}(\theta) = -\sum_{i=1}^{m}
\Big[y^{(i)} \log \hat y^{(i)}
+ \big(1-y^{(i)}\big) \log\big(1-\hat y^{(i)}\big)\Big] ,
$$

cioè la **cross-entropia binaria** (*binary cross-entropy*). Per
$y \in \{1,\dots,K\}$ la famiglia è la **categorica**: i parametri sono $K$
probabilità che sommano a $1$, il loro dominio è il simplesso, e la softmax vi
porta i $K$ logit. La loss diventa
$\mathcal{L}(\theta) = -\sum_i \log \hat y^{(i)}_{c_i}$, dove $c_i$ è la classe
vera dell'esempio $i$.

In generale, i tre casi seguono una sola regola: la funzione sull'ultimo strato
deve dare valori nel dominio del parametro. La retta reale, dominio della media
gaussiana, non richiede alcuna funzione; per l'intervallo $[0,1]$ della
Bernoulli si usa la sigmoide, per il simplesso della categorica la softmax. Non
sono le sole possibili: si preferiscono perché, essendo le inverse dei
{doc}`legami canonici </MachineLearning/apprendimento-supervisionato>`, danno
alla loss un gradiente rispetto ai logit pari alla differenza fra predizione e
risposta.

Ne segue anche il motivo per cui `nn.CrossEntropyLoss` di PyTorch richiede i
logit e non le probabilità. Componendo la softmax con il logaritmo si ottiene
$\log\hat y_c = z_c - \log\sum_k e^{z_k}$, un'espressione che si calcola in modo
stabile con il *log-sum-exp*. Se si applica prima la softmax e poi il logaritmo,
la loss diventa infinita quando $\hat y_c$ è così piccola da annullarsi in
virgola mobile.

Resta infine il legame con la {doc}`teoria dell'informazione
</Matematica/teoria-informazione>`. Sulla distribuzione empirica dei dati, la
cross-entropia fra bersaglio e modello coincide con la log-verosimiglianza
negativa media. Minimizzare la cross-entropia, avvicinare il modello ai dati
nel senso della divergenza KL e massimizzare la verosimiglianza sono tre
descrizioni della stessa operazione, e la procedura è partita dalla terza.

`````

### Le risposte di altra forma: il dominio è un catalogo

Errore quadratico e cross-entropia sono due voci di un elenco più lungo, e la
procedura le produce tutte. [Da una voce all'altra cambia anzitutto l'insieme in
cui la risposta può cadere]{.pt-matita}. Una durata non è mai negativa, una
proporzione è compresa fra zero e uno, una direzione ritorna su sé stessa dopo
un giro completo, un conteggio procede di uno in uno. Su ciascuno di questi
domini è definita almeno una distribuzione: scelta quella, cambia di conseguenza
la funzione sull'ultimo strato, e il resto della procedura è lo stesso.

```{figure} ../figures/il-dominio-sceglie-la-distribuzione.svg
:name: fig-dominio-distribuzione
:alt: Otto riquadri, in ciascuno la forma dell'insieme in cui vive la risposta disegnata a sinistra e a destra il nome della distribuzione che ci vive e che cosa si predice. Tutta la retta: gaussiana, un numero qualsiasi. I numeri positivi, cioè una semiretta che parte da zero: esponenziale o gamma, una durata o una grandezza. Un segmento fra zero e uno: beta, una proporzione. Un cerchio: von Mises, una direzione. Due caselle: Bernoulli, sì o no. K caselle: categorica, una classe fra K. I numeri interi a partire da zero, disegnati come punti staccati: Poisson, quante volte. Tre rette parallele: normale multivariata, più risposte insieme. In fondo, la riga che chiude: il dominio del parametro sceglie la funzione dell'ultimo strato, nessuna sulla retta, la sigmoide sul segmento, la softmax sulle caselle.
:width: 90%

Le due loss di sempre sono due voci di questo elenco, quella della retta intera
e quella delle caselle. Le altre si ricavano con la stessa procedura, cambiando
la famiglia.
```

Il catalogo della {numref}`fig-dominio-distribuzione`, ordinato dominio per
dominio, è di Prince {cite}`prince2023understanding`. Indica però soltanto
quali distribuzioni *possono* stare su ciascun dominio, senza scegliere fra di
esse. Sulla retta intera, ad esempio, oltre alla gaussiana sono definite anche
la distribuzione di Laplace, una campana appuntita che dà l'errore assoluto
invece del quadrato, e la mistura di gaussiane; la scelta fra le tre dipende
dai dati a disposizione.

I {doc}`modelli lineari generalizzati
</MachineLearning/apprendimento-supervisionato>` compiono la stessa operazione
senza reti. Scelgono una distribuzione, e un punteggio lineare ne fornisce il
parametro attraverso una funzione di legame, cioè la funzione che collega il
parametro al punteggio (per la Poisson il punteggio è il logaritmo della
media). Quando al posto del punteggio lineare c'è una rete, la funzione
dell'ultimo strato agisce come l'inversa della funzione di legame: porta dal
punteggio grezzo al parametro. Le regressioni lineare, logistica e di Poisson
sono varianti dello stesso schema.

## Quando l'incertezza cambia da punto a punto

Fin qui la larghezza della gaussiana è rimasta costante. È un'ipotesi forte,
che prende il nome di **omoschedasticità** (*homoscedasticity*): l'incertezza è
la stessa in ogni punto. La procedura, però, non obbliga a fissare la
larghezza. Se i parametri della distribuzione sono l'uscita della rete, e la
varianza è uno di questi parametri, anche la varianza può essere un'uscita
della rete. Si ottiene così la **regressione eteroschedastica**, un'idea già
nota in statistica, che Nix e Weigend affidarono a una rete nel 1994
{cite}`nix1994estimating`.

`````{tab} Elementare

Torniamo al righello e cambiamo una sola regola: adesso lo stampo non ha più
una larghezza fissa. A ogni turno la rete dichiara due cose invece di una, cioè
dove sta il centro e su quanta larghezza spargere la sabbia.

Sembra un vantaggio, ma è soprattutto una domanda in più a cui rispondere,
perché sbagliare la larghezza costa in tutti e due i versi. Se la sabbia è
sparsa stretta, i gettoni stanno tutti in un dito di righello: se la risposta
giusta cade lì la vincita è enorme, ma se cade appena fuori il mucchio è già
finito e la multa è pesantissima. Se la sabbia è sparsa larga, il mucchio copre
mezzo tavolo e la risposta giusta ci cade dentro di sicuro, ma lo strato è così
basso che anche un centro pieno frutta pochissimo. I dieci gettoni restano
dieci, e allargare il mucchio vuol dire assottigliarlo.

[Alla rete conviene dunque dichiarare quanto è sicura, né più né
meno]{.pt-matita}. Nei turni facili stringe il mucchio e incassa molto; in
quelli difficili lo allarga e si protegge, accettando uno strato basso. Il
calcolo lo conferma: la larghezza che rende di più è l'errore tipico della
rete, che si ottiene facendo la media degli errori al quadrato e prendendone la
radice.

Questo gioco ha però un punto debole. Una rete pigra può accorgersi che
dichiararsi incerta costa poco e le permette di smettere di mirare: sui turni
difficili allarga il mucchio, la multa diventa comunque sopportabile, e lì non
si sforza più di trovare il centro giusto. Il rimedio più usato sta nel modo di
allenarsi: all'inizio lo stampo ha la stessa larghezza a ogni turno, così alla
rete resta soltanto da mirare, e quando ha imparato sceglie anche la larghezza.

Il gioco ha anche un limite. La larghezza dichiarata dice quanto variano i
risultati nei turni che la rete ha già visto, ma non dice niente su quanto poco
ne sappia davanti a un turno di un genere mai capitato prima. In quel caso la
rete dichiara comunque una larghezza, con la stessa sicurezza di sempre, e nel
gioco non c'è niente che la smentisca.

`````

`````{tab} Superiore

La rete $f_\theta$ ha due uscite, $f_1$ e $f_2$. La prima è il centro,
$\mu = f_1(\mathbf{x})$; la seconda deve fornire una larghezza. Poiché una
larghezza è positiva per definizione, mentre l'uscita di uno strato lineare può
non esserlo, la si fa passare per una funzione a valori positivi. La scelta
comune è interpretarla come il logaritmo dello scarto tipico,
$\sigma = \exp\big(f_2(\mathbf{x})\big)$, che copre tutti gli ordini di
grandezza senza richiedere alla rete uscite grandi. (Questa $\sigma$ è la
larghezza della gaussiana, e non ha niente a che vedere con la $\sigma(\cdot)$
della classificazione binaria, che è la sigmoide: la prima è un numero, la
seconda una funzione.) La loss diventa

$$
\mathcal{L}(\theta) = \sum_{i=1}^{m}
\left[\log \sigma_i
+ \frac{\big(y^{(i)} - \mu_i\big)^2}{2\sigma_i^{2}}\right]
+ \frac{m}{2}\log 2\pi ,
$$

e i due addendi vanno letti insieme, perché agiscono in senso opposto. Il
secondo è l'errore quadratico pesato: un punto su cui la rete si è dichiarata
incerta pesa meno, cosa che con la varianza fissa non era possibile. Il primo è
la penalità per essersi dichiarati incerti; senza di esso il minimo si avrebbe
per $\sigma_i \to \infty$ per ogni $i$, cioè rinunciando del tutto a prevedere.

Che la penalità sia tarata correttamente si verifica fissando $\mu$ e
annullando la derivata rispetto a $\sigma$. Si ottiene
$\hat\sigma^2 = (y-\mu)^2$ sul singolo punto e, su un gruppo di punti che
condividono la stessa larghezza, la media dei quadrati dei residui. [La
larghezza ottima è quindi lo scarto quadratico medio, cioè la loss chiede di
dichiarare l'incertezza che effettivamente si ha]{.pt-matita}.

Il caso del singolo punto pone però un problema. Se la rete riesce a far
coincidere $\mu_i$ con $y^{(i)}$, il residuo è nullo, l'ottimo è
$\sigma_i \to 0$ e la loss decresce senza limite, perché
$\log\sigma_i \to -\infty$. Una densità, infatti, può crescere a piacere, e con
una sola osservazione e la media incognita la stima di massima verosimiglianza
della varianza non esiste {cite}`detlefsen2019reliable`. In pratica si impone a
$\sigma$ un limite inferiore, oppure si stima la larghezza su punti che non
hanno contribuito a fissare il centro.

Restano due limiti. Il primo è che, dove il centro è difficile da stimare, la
rete può abbassare la loss gonfiando $\sigma_i$ invece di migliorare $\mu_i$.
Il gradiente rispetto a $\mu_i$ contiene un fattore $1/\sigma_i^2$, e da quel
momento, su quei punti, il centro quasi non si corregge più. Per questa ragione
l'addestramento congiunto di media e varianza è instabile, e di solito si
ottimizza prima il solo centro, con $\sigma$ costante, e poi centro e varianza
insieme; Detlefsen e colleghi propongono invece di non aggiornarli mai nello
stesso passo {cite}`detlefsen2019reliable`. Il secondo è che la varianza
predetta descrive il rumore dei dati, non l'ignoranza del modello. In una zona
dello spazio degli ingressi in cui non cade nemmeno un esempio di
addestramento, la rete dichiarerà una larghezza qualsiasi, con la stessa
certezza che mostra altrove.

`````

## In pratica, con NumPy

Un solo programma in NumPy verifica tre affermazioni. Nel codice, NLL è la sigla
inglese della log-verosimiglianza negativa e SSE quella della somma dei quadrati
dei residui. La prima affermazione è che, a varianza fissa, la
log-verosimiglianza negativa è la SSE moltiplicata per un numero fisso (0,5 con
larghezza 1), più una costante. La seconda è che la larghezza scelta dalla
verosimiglianza è lo scarto quadratico medio, e che il costo cresce sia
allargandola sia stringendola. La terza è che due modelli con lo stesso centro,
e quindi con lo stesso errore quadratico, si distinguono non appena si considera
l'incertezza dichiarata.

```python
import numpy as np

rng = np.random.default_rng(0)

# Duecento misure. La media vera e' una retta; il rumore no: nella meta'
# destra e' sei volte piu' largo che nella sinistra.
n = 200
x = np.sort(rng.uniform(0, 1, n))
sigma_vero = np.where(x < 0.5, 0.1, 0.6)
y = 2 * x + 1 + rng.normal(0, sigma_vero)

# Un solo centro per tutti e due i modelli: la retta ai minimi quadrati.
a, b = np.polyfit(x, y, 1)
residui = y - (a * x + b)

def nll(residui, sigma):
    "log-verosimiglianza gaussiana cambiata di segno, sommata sugli esempi"
    return np.sum(0.5 * np.log(2 * np.pi * sigma**2)
                  + residui**2 / (2 * sigma**2))

# 1. A larghezza fissa la NLL e' un multiplo della SSE piu' una costante.
sse = np.sum(residui**2)
print(f"NLL(sigma=1) = {nll(residui, 1.0):.3f}")
print(f"0,5 * SSE    = {0.5 * sse:.3f}   differenza = "
      f"{nll(residui, 1.0) - 0.5 * sse:.3f}")
print(f"n/2 * log(2 pi) = {n / 2 * np.log(2 * np.pi):.3f}")

# 2. Se la larghezza la sceglie la verosimiglianza, il minimo cade sullo
#    scarto quadratico medio: sia stringere sia allargare costa.
rmse = np.sqrt(np.mean(residui**2))
print(f"\nscarto quadratico medio: {rmse:.3f}")
for s in [0.5 * rmse, rmse, 2 * rmse, 10 * rmse]:
    print(f"  sigma = {s:.3f}  ->  NLL = {nll(residui, s):.1f}")

# 3. Stesso centro, stesso errore quadratico, due modi di dichiarare
#    l'incertezza: uno solo per tutti, oppure uno per meta'.
sinistra = x < 0.5
s_sx = np.sqrt(np.mean(residui[sinistra]**2))
s_dx = np.sqrt(np.mean(residui[~sinistra]**2))
print(f"\nerrore quadratico medio: {np.mean(residui**2):.4f} (uguale)")
print(f"una larghezza sola:  sigma = {rmse:.3f}          "
      f"NLL = {nll(residui, rmse):.1f}")
etero = nll(residui[sinistra], s_sx) + nll(residui[~sinistra], s_dx)
print(f"una per meta':       sigma = {s_sx:.3f} e {s_dx:.3f}  NLL = {etero:.1f}")
```

```text
NLL(sigma=1) = 201.416
0,5 * SSE    = 17.628   differenza = 183.788
n/2 * log(2 pi) = 183.788

scarto quadratico medio: 0.420
  sigma = 0.210  ->  NLL = 271.6
  sigma = 0.420  ->  NLL = 110.2
  sigma = 0.840  ->  NLL = 173.8
  sigma = 4.199  ->  NLL = 471.7

errore quadratico medio: 0.1763 (uguale)
una larghezza sola:  sigma = 0.420          NLL = 110.2
una per meta':       sigma = 0.115 e 0.552  NLL = 26.8
```

La differenza fra le prime due righe stampate è $183{,}788$, cioè il valore
della terza riga. Questa costante vale $\frac{m}{2}\log 2\pi$ (nel codice il
numero $m$ di esempi si chiama `n`) e non dipende dai residui: minimizzare la
log-verosimiglianza negativa a larghezza fissa e minimizzare la somma dei
quadrati portano quindi allo stesso punto.

Il secondo gruppo di righe mostra che sbagliare la larghezza ha un costo in
entrambi i versi: dimezzandola la loss passa da $110{,}2$ a $271{,}6$,
decuplicandola sale a $471{,}7$. Il minimo cade su $0{,}420$, che è appunto lo
scarto quadratico medio.

Nel terzo gruppo l'errore quadratico medio vale $0{,}1763$ per tutti e due i
modelli, perché il centro è lo stesso, e non ha modo di preferirne uno. La loss
costruita con la procedura scende invece da
$110{,}2$ a $26{,}8$, e le due larghezze che sceglie, $0{,}115$ e $0{,}552$,
sono vicine a quelle con cui i dati sono stati generati, $0{,}1$ e $0{,}6$.

`````{tab} Elementare

```{admonition} Da ricordare
:class: important
- La loss, cioè la multa con cui si addestra una rete, si ricava da due domande:
  che forma ha la risposta e, se è un numero, con quale stampo si spargono i
  gettoni?
- Il passaggio decisivo è che la rete non risponde più con un numero, ma dice
  come spargere dieci gettoni sulle risposte possibili. I gettoni sono soltanto
  dieci: metterne di più su una risposta vuol dire toglierli a un'altra, e
  dichiarare significa esporsi.
- Da qui la multa discende direttamente. Con i gettoni sparsi a campana su un
  righello si ottiene la distanza al quadrato, cioè il consueto errore
  quadratico; con i gettoni nelle caselle si ottiene la cross-entropia, che
  punisce una sicurezza sbagliata molto più dell'incertezza.
- Con l'errore quadratico il centro migliore è la media delle risposte, con la
  distanza semplice è la mediana. La media, però, può non somigliare a nessuno
  dei casi da cui è calcolata.
- La funzione posta in fondo alla rete (la sigmoide con due risposte, la
  softmax con molte) serve a rendere valida la distribuzione dei gettoni:
  nessuna quantità negativa, e il totale giusto.
- Se la rete dichiara anche su quanta larghezza spargere la sabbia, impara a
  dire quanto può variare la risposta. Allargare protegge ma rende poco,
  stringere rende molto ma espone a multe pesanti; il risultato migliore si
  ottiene dichiarando l'incertezza che si ha davvero. È però l'incertezza dei
  casi già visti: davanti a un caso di un genere mai capitato, la rete dichiara
  comunque una larghezza.
```

`````

`````{tab} Superiore

```{admonition} Da ricordare
:class: important
- La procedura consiste di quattro mosse: si sceglie una famiglia
  $p(y \mid \boldsymbol{\lambda})$ sul dominio delle risposte, si pone
  $\boldsymbol{\lambda} = f_\theta(\mathbf{x})$, si massimizza la
  verosimiglianza dei dati e, a questo scopo, si minimizza la
  log-verosimiglianza negativa, che è la loss.
- Le loss note ne sono casi particolari: gaussiana a varianza fissa → minimi
  quadrati; Bernoulli → cross-entropia binaria; categorica → cross-entropia
  multiclasse. Le ipotesi sotto cui i minimi quadrati danno la stima di massima
  verosimiglianza sono dunque tre, e vanno dichiarate: gaussianità,
  indipendenza condizionata, varianza costante.
- Indipendentemente dalla gaussianità, il rischio quadratico è minimizzato da
  $\mathbb{E}[y\mid\mathbf{x}]$, con errore residuo pari alla varianza
  condizionata; in una famiglia che non contiene la media condizionata, il
  minimo è la funzione più vicina a essa in media quadratica. Il rischio
  assoluto è minimizzato da una mediana condizionata, la perdita 0-1 su $y$
  discreta dalla moda, la log-verosimiglianza negativa di Bernoulli e categorica
  dalla distribuzione condizionata intera. La media di esiti molto diversi può
  non somigliare a nessuno di essi.
- La funzione sull'ultimo strato porta l'uscita nel dominio del parametro:
  nessuna per $\mu \in \mathbb{R}$, di solito la sigmoide per $[0,1]$ e la
  softmax per il simplesso.
- La regressione eteroschedastica fa predire alla rete anche $\sigma$, e la
  loss diventa $\sum_i [\log\sigma_i + (y^{(i)}-\mu_i)^2 / (2\sigma_i^2)]$,
  cioè un errore pesato più la penalità per essersi dichiarati incerti. Senza
  il termine $\log\sigma_i$ il minimo si avrebbe per $\sigma \to \infty$.
- Restano due limiti. Il gradiente rispetto a $\mu_i$ contiene un fattore
  $1/\sigma_i^2$, quindi gonfiare $\sigma$ quasi arresta l'apprendimento del
  centro; inoltre la varianza predetta descrive il rumore dei dati, non
  l'ignoranza del modello fuori dai dati visti.
```

`````

A questo punto si sa costruire la loss per un problema nuovo, anche quando il
problema non somiglia a nessuno di quelli visti finora: si guarda quale forma ha
la risposta, si sceglie una distribuzione definita su quel dominio, se ne fanno
dare i parametri alla rete e se ne scrive il logaritmo cambiato di segno. Resta
la domanda per cui la loss è stata costruita: ora che $\mathcal{L}(\theta)$ è
definita, come si trovano i pesi che la rendono minima? Rispondono la
backpropagation, che calcola la pendenza della loss rispetto a ciascuno dei
parametri, e la discesa del gradiente, che usa quelle pendenze per spostare i
pesi.
