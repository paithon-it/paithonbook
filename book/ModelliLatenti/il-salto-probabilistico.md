---
titolo_ricerca: "VAE: ELBO e trucco della riparametrizzazione"
descrizione: "Come si passa dall'autoencoder al VAE: la posterior approssimata,
  i due termini dell'ELBO, la riparametrizzazione e che cosa il VAE non fa
  bene."
---
# Il salto probabilistico: l’ELBO e la riparametrizzazione

L’autoencoder della {doc}`sezione su comprimere e ricostruire
</ModelliLatenti/comprimere-e-ricostruire>` si è fermato davanti a un problema
preciso. La sua funzione obiettivo misura soltanto la ricostruzione, e non dice
niente su come si dispongono i codici nello spazio latente: per questo, in un
latente costruito così, non si sa dove campionare un codice nuovo.

Si cambia allora del tutto la funzione obiettivo. Invece di misurare quanto la
ricostruzione somiglia al dato, ci si chiede quanto era probabile che il modello
generasse proprio questa cifra. In altri termini, si massimizza
$\log p_\theta(\mathbf{x})$, la log-verosimiglianza dei dati sotto il modello a
variabile latente. A prima vista sembra
un passo indietro, perché $p_\theta(\mathbf{x})$ è l’integrale che non
si sa calcolare. Vedremo invece che è la domanda giusta, e che non occorre
aggiungere la regola che mancava all’autoencoder, cioè dove vanno messi i
codici: nasce dal tentativo di approssimare quell’integrale.

Il percorso è fatto di quattro passi. Il primo è l’integrale che non si può
calcolare. Il secondo è la distribuzione di proposta
$q_\phi(\mathbf{z} \mid \mathbf{x})$, che indica dove conviene cercare. Il
terzo è il limite inferiore che se ne ricava, l’ELBO, composto da due termini
con un significato preciso. Il quarto è la riparametrizzazione, senza la quale
il gradiente non arriverebbe fino all’encoder.

## Il conto che non si può fare

L’apertura del capitolo ha già descritto questo calcolo a parole, con l’esempio
dei sacchetti di biglie. La probabilità di un dato si ottiene considerando
tutte le cause nascoste possibili: per ciascuna si prende quanto bene spiega il
dato, lo si pesa con la probabilità della causa stessa, e si sommano i
risultati. Con due sacchetti la somma ha due addendi; con un latente continuo
di $L$ numeri diventa un integrale su $\mathbb{R}^L$.

`````{tab} Elementare

Se non si può sommare su tutte le schede possibili, viene spontaneo affidarsi
al caso. Peschi mille schede a caso, per ciascuna guardi quanto bene spiega la
cifra che hai in mano, fai la media e ottieni una stima. È un metodo corretto,
e in molti problemi funziona.

Qui però non funziona, perché fra tutte le schede possibili quelle che spiegano
*questa* cifra sono pochissime. Se ne peschi mille a caso, quasi tutte
descrivono qualcosa che con la tua cifra non ha niente a che fare, e
contribuiscono alla media con zero. Il valore vero sta tutto nelle pochissime
schede fortunate che la spiegano: se non capita di pescarle, la media risulta
troppo bassa, e nessuno se ne accorge.

La difficoltà cresce in fretta man mano che la scheda si allunga. Con una
scheda di un numero solo le schede fortunate escono quasi sempre; con una
scheda di quaranta numeri non escono quasi mai. Succede lo stesso quando si
prova a indovinare una parola scegliendo le lettere a caso. Per una parola di
quattro lettere dell’alfabeto italiano le combinazioni possibili sono circa
duecentomila, e la parola giusta si può ancora indovinare; per una parola di
quaranta lettere il numero delle combinazioni ha cinquantatré cifre, e
indovinarla non è più possibile. Ogni lettera in più, infatti, non aggiunge
qualche possibilità: moltiplica quelle che c’erano.

`````

`````{tab} Superiore

Lo stimatore Monte Carlo dal prior,

$$
\hat{p}(\mathbf{x}) = \frac{1}{S} \sum_{s=1}^{S}
p_\theta(\mathbf{x} \mid \mathbf{z}^{(s)}),
\qquad \mathbf{z}^{(s)} \sim p(\mathbf{z}),
$$

dove $S$ è il numero di campioni e $\mathbf{z}^{(s)}$ l’$s$-esimo campione,
approssima $p_\theta(\mathbf{x})$ senza distorsione, ma in pratica è
inutilizzabile. Infatti $p_\theta(\mathbf{x} \mid \mathbf{z})$, come funzione
di $\mathbf{z}$, è concentrata in una regione la cui massa sotto il prior decade
esponenzialmente con $L$. Ne segue che la somma è dominata da pochissimi
termini, e che anche la sua varianza relativa cresce esponenzialmente.

Le conseguenze sono due, e si misurano su un caso in cui $p_\theta(\mathbf{x})$
è nota in forma chiusa. La prima è che in scala logaritmica la
stima è distorta verso il basso, perché $\log$ è concava e la disuguaglianza di
Jensen impone $\mathbb{E}[\log \hat{p}] \le \log \mathbb{E}[\hat{p}] = \log
p_\theta(\mathbf{x})$. La seconda riguarda la frazione del totale che spetta al
campione con il peso maggiore, una quantità che misura direttamente quanto la
stima dipenda da pochi campioni: mentre $L$ va da 1 a 40, questa frazione passa
da un valore trascurabile a un terzo del totale.

`````

L’esperimento che segue usa un modello giocattolo, scelto apposta perché la
risposta giusta si conosce in anticipo: così la stima si può confrontare con
il valore vero, invece di accettarla sulla fiducia. La causa nascosta è un
vettore estratto a caso attorno allo zero, e il dato è quella causa più un
piccolo scarto, estratto anch’esso a caso. In un caso così semplice la
probabilità del dato si calcola con carta e penna.

Nella tabella la colonna «dimensioni» indica quanti numeri compongono la causa
nascosta, da uno a quaranta. Le colonne «vero» e «stimato» riportano il
logaritmo naturale della probabilità, perché la probabilità stessa è troppo
piccola per essere letta: a quaranta dimensioni vale circa $e^{-47}$, un numero
con venti zeri dopo la virgola. In questa scala la differenza fra due valori si
misura in nat, e ogni nat corrisponde a un fattore 2,718 fra le due
probabilità. Uno scarto di dieci nat equivale a dieci fattori 2,718
moltiplicati uno dopo l’altro, cioè a una probabilità ventiduemila volte più
piccola. La colonna più importante è quella dell’errore, cioè la differenza fra
il valore stimato e quello vero.

```python
import math
import torch

torch.manual_seed(0)
# un thread solo: i numeri non dipendono da quanti nuclei ha la macchina
torch.set_num_threads(1)

# modello giocattolo: z ~ N(0, I), x|z ~ N(z, sigma^2 I). Qui p(x) si sa:
# marginalizzando due gaussiane ne esce una sola, N(0, (1 + sigma^2) I).
SIGMA, CAMPIONI = 0.5, 100_000


def log_p_vero(x):
    var = 1 + SIGMA ** 2
    return (-0.5 * (x ** 2).sum() / var
            - 0.5 * len(x) * math.log(2 * math.pi * var)).item()


def log_p_stimato(x, campioni=CAMPIONI):
    """La media di p(x|z) su z sorteggiati dal prior, in scala logaritmica."""
    z = torch.randn(campioni, len(x))
    log_p_x_dato_z = (-0.5 * ((x - z) ** 2).sum(1) / SIGMA ** 2
                      - 0.5 * len(x) * math.log(2 * math.pi * SIGMA ** 2))
    return torch.logsumexp(log_p_x_dato_z, 0).item() - math.log(campioni), log_p_x_dato_z


print(f"{'dimensioni':>10} {'log p(x) vero':>14} {'stimato':>10} "
      f"{'errore':>8} {'peso del piu grosso':>21}")
for L in (1, 2, 5, 10, 20, 40):
    x = torch.full((L,), 0.6)          # un dato qualunque, lo stesso in ogni dimensione
    stima, pesi = log_p_stimato(x)
    quota = (pesi.max() - torch.logsumexp(pesi, 0)).exp().item()
    print(f"{L:>10} {log_p_vero(x):>14.2f} {stima:>10.2f} "
          f"{stima - log_p_vero(x):>8.2f} {quota:>20.1%}")
```

```text
dimensioni  log p(x) vero    stimato   errore   peso del piu grosso
         1          -1.17      -1.17     0.00                 0.0%
         2          -2.35      -2.35     0.00                 0.0%
         5          -5.87      -5.86     0.01                 0.1%
        10         -11.75     -11.83    -0.08                 2.1%
        20         -23.49     -24.27    -0.78                20.6%
        40         -46.98     -57.04   -10.06                35.1%
```

Quando la causa nascosta è un numero solo, centomila campioni danno la risposta
esatta a due cifre decimali. Con quaranta numeri la stima sbaglia di dieci nat,
cioè indica una probabilità ventiduemila volte più piccola di quella vera. Si
noti che, al crescere delle dimensioni, l’errore va sempre nella stessa
direzione: la stima è per difetto. Con poche dimensioni la stima oscilla ancora
nei due versi (a cinque dimensioni l’errore è positivo di un centesimo), ma
quando le dimensioni crescono la tendenza verso il basso diventa schiacciante.

L’ultima colonna a destra spiega il perché: su centomila campioni, uno solo
contribuisce per il trentacinque per cento del totale. [Più che da una media,
la stima dipende da un colpo di fortuna]{.pt-matita}.

Quaranta numeri non sono un caso estremo: il latente delle cifre ne ha
soltanto otto, ma quello di
{doc}`Stable Diffusion </ModelliDiffusione/stable-diffusion>`, il modello che
genera un’immagine a partire da una frase scritta e funziona anche su un
computer di casa, ne ha sedicimila.

## Campionare dove serve: la posterior approssimata

Se il problema è che si campiona nella regione sbagliata, il rimedio è
campionare in quella giusta. La regione giusta dipende dal dato: è fatta dei
valori del latente compatibili con *questa* cifra, descritti dalla
**posterior** $p_\theta(\mathbf{z} \mid \mathbf{x})$ (dall’inglese, «ciò che
viene dopo»). La posterior rappresenta ciò che si sa della causa nascosta dopo
aver visto il dato, così come il prior rappresenta ciò che se ne sa prima.
Calcolarla non è possibile, perché servirebbe l’integrale che non si sa
calcolare, ma la si può approssimare con una rete che riceve $\mathbf{x}$ e
propone una distribuzione sul latente: è l’encoder, che qui si scrive
$q_\phi(\mathbf{z} \mid \mathbf{x})$.

In pratica, invece di campionare dal prior, si campiona da $q_\phi(\mathbf{z}
\mid \mathbf{x})$, e la stima diventa la media dei pesi dei campioni: il peso
di un campione è il rapporto fra la probabilità che il modello dà al campione e
al dato insieme e quella che la proposta dà al campione. Questo procedimento è
il **campionamento per importanza**, lo stesso *importance sampling* dei
{doc}`metodi Monte Carlo
</ReinforcementLearning/monte-carlo>` del reinforcement learning. Se la
proposta somiglia alla posterior, i pesi sono quasi uguali fra loro, e la stima
ha quindi poca varianza. L’encoder ha lo stesso ruolo che aveva
nell’autoencoder semplice, con una sola differenza: invece di un codice,
propone una zona.

`````{tab} Elementare

Devi trovare una persona in una città che non conosci. Se ti affidi al caso,
apri l’elenco del telefono a una pagina qualsiasi e chiami un numero: in una
città grande, così, non la trovi mai. Il metodo sensato è chiedere a qualcuno
che la conosce in quale quartiere abita, andare in quel quartiere e cercarla
lì.

Cercare soltanto dove ti ha indicato il conoscente non fa perdere niente: la
stima tiene conto apposta del fatto che hai guardato in una parte sola della
città, e per questo resta giusta. Serve però una condizione: il conoscente non
deve mai escludere del tutto un quartiere in cui la persona potrebbe abitare,
perché lì nessuno andrebbe a cercarla e la stima non se ne accorgerebbe. Nel
nostro caso il suo consiglio è una zona sfumata, che si dirada man mano che ci
si allontana ma non esclude nessun quartiere, e la condizione vale sempre. Per
come la si calcola davvero, però, si ottiene una **stima prudente** al posto
della probabilità vera: un numero che sta sicuramente sotto quello giusto.

La stima sta sotto, e non sopra, per l’ordine in cui si fanno due operazioni,
la media e lo schiacciamento dei numeri; la parte di città in cui si cerca non
c’entra. I numeri in gioco sono
minuscoli, e per maneggiarli si schiacciano: di ciascuno si tiene soltanto
quanti zeri ha, cioè il suo ordine di grandezza, che i matematici chiamano
logaritmo. Prendi ad esempio 1 e 100, la cui media è 50,5. Schiacciati
diventano 0 e 2, la cui media è 1; e 1, riportato alla scala di prima, torna a
valere 10. Si ottiene dieci invece di cinquanta, perché il 100, che nella media
vera contava quasi da solo, nella media dei numeri schiacciati non pesa quasi
niente. Noi sappiamo calcolare soltanto la media dei numeri schiacciati, e il
valore vero, cioè la media dei numeri veri, sta sempre più in alto.

[Il divario fra la stima prudente e il valore vero dipende soltanto dalla
qualità del consiglio]{.pt-matita}: se il conoscente sapeva davvero il
quartiere, il divario è quasi zero; se ha tirato a indovinare, è grande.

Da qui viene il vantaggio che rende utile tutto il procedimento. Vorremmo
ottenere due risultati: un modello che spieghi bene i dati e un archivista, il
conoscente della città, che sappia dire dove guardare. Spingendo in alto la
stima prudente si ottengono tutti e due insieme, perché la stima sale sia
quando il modello migliora sia quando il consiglio dell’archivista diventa più
preciso. Quasi sempre migliorano tutti e due, e non uno a spese dell’altro, ma
non sempre.

`````

`````{tab} Superiore

La derivazione più comune dell’ELBO passa per la disuguaglianza di Jensen. Qui
si segue invece quella di Kingma e Welling {cite}`kingma2019introduction`, che
non usa alcuna disuguaglianza: scrive un’identità esatta e riconosce il limite
in uno dei suoi addendi. Questa strada richiede un passaggio in più, ma
conserva un’informazione che l’altra perde: non dice soltanto che il limite sta
sotto, ma anche *di quanto*.

Si introduce una distribuzione ausiliaria $q_\phi(\mathbf{z} \mid \mathbf{x})$,
detta **modello di inferenza** (*inference model*) o posterior approssimata, i
cui parametri $\phi$ sono condivisi da tutti i dati. L’inferenza variazionale
classica ottimizza una distribuzione separata per ogni esempio; qui, invece,
una sola rete la produce per qualunque $\mathbf{x}$ con una passata in avanti,
e si parla allora di inferenza variazionale *ammortizzata*
{cite}`kingma2019introduction`. Una rete condivisa, però, può approssimare la
posterior di un singolo dato peggio di un’ottimizzazione dedicata, e il divario
che compare nell’identità seguente ne risente. Veniamo all’identità esatta.
Poiché $\log p_\theta(\mathbf{x})$ non dipende da $\mathbf{z}$, lo si può
portare dentro un valore atteso rispetto a $q_\phi$ senza cambiarlo:

$$
\log p_\theta(\mathbf{x})
= \mathbb{E}_{q_\phi(\mathbf{z} \mid \mathbf{x})}
\!\left[\log \frac{p_\theta(\mathbf{x}, \mathbf{z})}{q_\phi(\mathbf{z} \mid \mathbf{x})}\right]
+ \mathbb{E}_{q_\phi(\mathbf{z} \mid \mathbf{x})}
\!\left[\log \frac{q_\phi(\mathbf{z} \mid \mathbf{x})}{p_\theta(\mathbf{z} \mid \mathbf{x})}\right],
$$

e i passaggi che la producono sono tre. Nel primo la log-verosimiglianza entra
nel valore atteso rispetto a $q_\phi$, il che è lecito perché non dipende da
$\mathbf{z}$ e perché $q_\phi$ è normalizzata. Nel secondo si applica la
definizione di probabilità condizionata, $p_\theta(\mathbf{z} \mid \mathbf{x})
= p_\theta(\mathbf{x}, \mathbf{z}) / p_\theta(\mathbf{x})$. Nel terzo si
moltiplica e si divide per $q_\phi(\mathbf{z} \mid \mathbf{x})$ dentro il
logaritmo, che poi si spezza in due. È quest’ultimo passaggio, e non i primi
due, a far comparire l’ELBO. Perché il secondo addendo sia finito occorre che
$p_\theta(\mathbf{z} \mid \mathbf{x})$ sia positiva ovunque lo sia
$q_\phi(\mathbf{z} \mid \mathbf{x})$, cioè che l’encoder non proponga zone che
il modello dichiara impossibili. Qui la condizione vale sempre: la posterior
vera è proporzionale a $p_\theta(\mathbf{x} \mid \mathbf{z})\, p(\mathbf{z})$,
e con un prior gaussiano e una verosimiglianza positiva ovunque nessuno dei due
fattori si annulla.

I due addendi hanno ciascuno un nome. Il primo è l’ELBO (*evidence lower
bound*, limite inferiore dell’evidenza); il secondo è la divergenza di
Kullback–Leibler fra la posterior approssimata e quella vera. L’ordine dei suoi
argomenti, con $q_\phi$ a sinistra, è imposto dal campionamento: i valori
attesi si prendono rispetto a $q_\phi$ perché da $q_\phi$ si sa campionare,
mentre con l’ordine inverso servirebbero campioni dalla posterior vera, che è
la distribuzione ignota. Si ha quindi

$$
\log p_\theta(\mathbf{x}) = \mathcal{E}_{\theta,\phi}(\mathbf{x})
+ D_{\mathrm{KL}}\!\big(q_\phi(\mathbf{z} \mid \mathbf{x})
\,\|\, p_\theta(\mathbf{z} \mid \mathbf{x})\big)
\;\ge\; \mathcal{E}_{\theta,\phi}(\mathbf{x}),
$$

dove $\mathcal{E}_{\theta,\phi}(\mathbf{x})$ è l’ELBO; la disuguaglianza vale
perché una divergenza di Kullback–Leibler non è mai negativa. Da questa
identità discendono due fatti fondamentali per il metodo
{cite}`kingma2019introduction`:

- il divario fra l’ELBO e la log-verosimiglianza vera *è* la divergenza fra la
  posterior approssimata e quella vera: non ne è soltanto limitato, le è
  uguale. Di conseguenza, [un encoder perfetto rende l’ELBO esatto]{.pt-matita};
- massimizzando l’ELBO rispetto a $\theta$ e $\phi$ insieme si ottengono due
  risultati con un’unica ottimizzazione: si spinge verso l’alto, in modo
  approssimato, $\log p_\theta(\mathbf{x})$, cioè si migliora il modello
  generativo, e si riduce il divario, cioè si migliora l’encoder. È il
  vantaggio che Kingma e Welling chiamano «due al prezzo di uno»
  (*two for one*).

Per confronto, la strada di Jensen parte dall’identità del campionamento per
importanza, che vale esattamente con la stessa $q_\phi$:

$$
p_\theta(\mathbf{x}) = \mathbb{E}_{q_\phi(\mathbf{z} \mid \mathbf{x})}\!\left[\frac{p_\theta(\mathbf{x}, \mathbf{z})}{q_\phi(\mathbf{z} \mid \mathbf{x})}\right],
$$

purché $q_\phi$ sia positiva dove lo è la posterior. Il rapporto corregge il
fatto di aver campionato dove suggeriva l’encoder invece che dal prior. Con $S$
campioni da $q_\phi$ si ottiene uno stimatore non distorto di
$p_\theta(\mathbf{x})$, la cui varianza è tanto più piccola quanto più $q_\phi$
è vicina alla posterior; è lo stimatore con cui si valuta un VAE già addestrato
{cite}`kingma2019introduction`. Se si porta il logaritmo dentro il valore
atteso, la disuguaglianza di Jensen dà l’ELBO; se lo si porta dentro soltanto
dopo aver mediato $K$ pesi, si ottiene

$$
\mathcal{E}_K(\mathbf{x}) = \mathbb{E}_{\mathbf{z}^{(1)}, \dots, \mathbf{z}^{(K)} \sim q_\phi}\!\left[\log \frac{1}{K} \sum_{k=1}^{K} \frac{p_\theta(\mathbf{x}, \mathbf{z}^{(k)})}{q_\phi(\mathbf{z}^{(k)} \mid \mathbf{x})}\right],
$$

cioè il limite dell’*importance weighted autoencoder* (IWAE)
{cite}`burda2016importance`. Per $K = 1$ coincide con l’ELBO, non decresce al
crescere di $K$ e, se il peso
$p_\theta(\mathbf{x}, \mathbf{z}) / q_\phi(\mathbf{z} \mid \mathbf{x})$ è
limitato, tende a $\log p_\theta(\mathbf{x})$ per $K \to \infty$. Conserva
però, attenuato, il difetto della stima dal prior: in alta dimensione i pesi
tornano a concentrarsi su pochi campioni, e per ogni dato servono $K$ passate
del decoder.

Più avanti, la sezione {doc}`Come funziona la diffusione
</ModelliDiffusione/come-funziona>` userà una versione ripesata dell’ELBO, cioè
del caso $K = 1$. Chi ha letto la {doc}`sezione su riduzione e
clustering </MachineLearning/riduzione-clustering>` riconosce invece fin d’ora
la struttura dell’algoritmo EM, che migliora il limite alternativamente
rispetto a $q$ e rispetto a $\theta$. La differenza è che qui $q$ non si
calcola in forma chiusa, ma si apprende.[^mcem]

`````

[^mcem]: Un terzo modo rinuncia alla forma chiusa senza rinunciare alla
    posterior esatta: è il *Monte Carlo EM* di Wei e Tanner
    {cite}`wei1990monte`. Dalla posterior si sa campionare (spesso con una
    catena di Markov) ma l’attesa del passo E non ha forma chiusa, e la si
    sostituisce con la media su un campione di latenti; il passo M resta
    quello. Gli svantaggi sono due. La monotonia si perde, perché il rumore del
    campione può far scendere la verosimiglianza da un’iterazione all’altra, e
    per convergere il campione deve crescere con le iterazioni. Inoltre ogni
    dato chiede la sua catena a ogni iterazione, quindi il metodo non lavora a
    piccoli lotti: Kingma e Welling lo mettono a confronto con il VAE e notano
    che sull’intero MNIST non si applica in modo efficiente
    {cite}`kingma2014auto`, ed è la ragione pratica per cui la $q$ si apprende.

```{figure} ../figures/elbo-il-divario.svg
:name: fig-elbo-divario
:alt: "Un grafico con i nat sull’asse verticale e l’addestramento su quello orizzontale. Due curve salgono verso destra. Quella in alto è una riga spessa che sale piano. Quella sotto parte molto più in basso e sale più in fretta, avvicinandosi alla prima senza mai raggiungerla. Due doppie frecce verticali misurano lo spazio fra le due curve, una nella prima metà e una più a destra, e la seconda è molto più corta della prima. Sotto il grafico una legenda in tre righe: la riga spessa è «quanto era probabile il dato, per davvero», che non si sa calcolare e «sale anche lui mentre il modello migliora»; la curva è «l’ELBO, che spingiamo in su», che sale per tutte e due le ragioni, modello migliore e divario più stretto; la doppia freccia è «il divario», quanto l’archivista sbaglia a dire dove guardare, e si stringe da sé."
:width: 82%

Il limite e il divario. La riga in alto è il valore che vorremmo conoscere e
non sappiamo calcolare; la curva è il valore che calcoliamo e spingiamo verso
l’alto. La distanza fra le due misura esattamente quanto la zona proposta
dall’encoder differisce da quella giusta. Le due curve salgono entrambe, ed è
questo l’aspetto essenziale: la curva in basso guadagna sia perché il tetto
si alza, sia perché lo raggiunge meglio. Le curve sono disegnate e non
misurate, perché la figura vuole mostrare la forma del divario e non la sua
grandezza, che dipende dal modello.
```

La curva di {numref}`fig-elbo-divario` sale quasi sempre per tutte e due le
ragioni, il modello migliore e il divario più stretto. Può anche succedere che
salga soltanto perché il divario si stringe, mentre il modello peggiora; è però
un’eccezione, che si accetta perché in cambio si ottiene un modello che si
addestra come qualunque altra rete.

## I due termini, e il costo di descrizione

Il limite inferiore così ottenuto si chiama **ELBO**, dall’inglese *evidence
lower bound*: sta sotto $\log p_\theta(\mathbf{x})$, detta evidenza, e a
differenza di questa si sa calcolare. Con questo nome compare ovunque, sia nel
codice sia negli articoli scientifici.

Scritto in un’unica espressione, l’ELBO è compatto ma poco leggibile. Separato
in due termini diventa invece la quantità che si scrive nel codice, e ciascuno
dei due termini ha un significato preciso.

`````{tab} Elementare

La stima prudente, cioè l'ELBO, si divide in due voci, e ciascuna è un costo,
che la abbassa.

La prima voce misura quanto male il copista ridipinge il quadro. È la perdita
di ricostruzione della sezione su comprimere e ricostruire, cioè la vecchia
domanda «la copia somiglia all’originale?».

La seconda voce misura quanto costa scrivere la scheda, e qui sta la novità:
la regola che mancava. Prima che archivista e copista cominciassero a lavorare
è stato fissato un **vocabolario comune**, che loro non possono cambiare. È
quella «zona della mappa decisa in anticipo» che mancava nella sezione su
comprimere e ricostruire: la stessa preferenza per il centro del righello (il
prior), vista questa volta da chi scrive la scheda. Il vocabolario comune è un
modo standard di descrivere un quadro, che vale per tutti i quadri e non è
stato adattato a nessuno in particolare. Quando l’archivista scrive una scheda,
paga soltanto per quanto si discosta da quel vocabolario: descrivere un quadro
come «uno dei soliti» non costa niente, mentre descriverlo nei dettagli, con
precisione al millimetro, costa molto.

L’archivista si trova così stretto fra due spinte opposte. Se resta sul vago,
la scheda costa poco ma il copista dipinge male; se è precisissimo, il copista
dipinge benissimo ma la scheda costa moltissimo. [Il punto di equilibrio è la
scheda più vaga che basta ancora al copista]{.pt-matita}: all’archivista si
chiede di essere tanto impreciso quanto può permettersi.

Questa imprecisione voluta riempie i buchi della mappa. Se ogni quadro
è descritto da un alone invece che da un punto, gli aloni di quadri diversi si
toccano e sulla mappa non restano zone vuote: una scheda inventata cade allora
dentro l’alone di qualche quadro.

C’è poi una seconda conseguenza, meno ovvia: il vocabolario comune è uno solo e
occupa una sola zona della mappa; per pagare poco, quindi, l’archivista non
deve soltanto essere vago, ma deve anche scrivere schede che stiano vicino a
quella zona. Così le schede si raccolgono tutte nella stessa regione, quella in
cui si andrà a pescare, ed è per questo che pescare funziona.

Il meccanismo ha però un punto di rottura. Se il vocabolario comune è troppo
povero, oppure se il copista è così bravo da non avere bisogno della scheda,
all’archivista conviene non scrivere niente: la scheda costa zero, e il copista
dipinge sempre lo stesso quadro medio. Il fenomeno si verifica davvero, e si
chiama **collasso della posterior** (*posterior collapse*): la zona proposta
dall’archivista è collassata sul vocabolario comune, e non dice più niente sul
singolo quadro.

`````

`````{tab} Superiore

Scomponendo $p_\theta(\mathbf{x}, \mathbf{z}) = p_\theta(\mathbf{x} \mid
\mathbf{z})\, p(\mathbf{z})$ dentro il logaritmo, l’ELBO si riscrive come

$$
\mathcal{E}_{\theta,\phi}(\mathbf{x}) =
\underbrace{\mathbb{E}_{q_\phi(\mathbf{z} \mid \mathbf{x})}
\big[\log p_\theta(\mathbf{x} \mid \mathbf{z})\big]}_{\text{ricostruzione}}
\;-\;
\underbrace{D_{\mathrm{KL}}\!\big(q_\phi(\mathbf{z} \mid \mathbf{x})
\,\|\, p(\mathbf{z})\big)}_{\text{costo di descrizione}},
$$

dove il primo termine premia i codici da cui il dato si ricostruisce bene, e il
secondo penalizza gli encoder che si allontanano dal prior. [Il secondo termine
è la regolarizzazione che mancava all’autoencoder: nessuno l’ha aggiunta,
perché è comparsa scomponendo l’ELBO in due addendi]{.pt-matita}. Questo
termine agisce però su un esempio alla volta; mediato sui dati, si scompone in
due parti {cite}`hoffman2016elbo`:

$$
\mathbb{E}_{p_{\text{dati}}}\big[D_{\mathrm{KL}}(q_\phi(\mathbf{z} \mid \mathbf{x}) \,\|\, p(\mathbf{z}))\big]
= I_q(\mathbf{x}; \mathbf{z}) + D_{\mathrm{KL}}\big(q_\phi(\mathbf{z}) \,\|\, p(\mathbf{z})\big),
$$

dove $q_\phi(\mathbf{z})$ è la posterior aggregata, cioè la media sui dati
delle posterior approssimate, e $I_q$ è
l’informazione mutua fra dato e codice sotto la congiunta
$p_{\text{dati}}(\mathbf{x})\, q_\phi(\mathbf{z} \mid \mathbf{x})$. Per
ottenere la scomposizione basta spezzare il logaritmo, $\log
\frac{q_\phi(\mathbf{z} \mid \mathbf{x})}{p(\mathbf{z})} = \log
\frac{q_\phi(\mathbf{z} \mid \mathbf{x})}{q_\phi(\mathbf{z})} + \log
\frac{q_\phi(\mathbf{z})}{p(\mathbf{z})}$, e prendere il valore atteso rispetto
alla congiunta. Il termine svolge quindi due funzioni insieme: avvicina
l’aggregato al prior, che è la regola cercata, e penalizza l’informazione che
il codice porta sul dato. È questa seconda spinta a far sì che il termine possa
spegnere intere componenti del latente.

Interpretare questo termine come un costo di codifica è preciso, e non è una
metafora. La divergenza di Kullback–Leibler dei richiami di matematica misura
di quanto si allunga in media un messaggio codificato con la distribuzione
sbagliata (là in bit, qui in nat: cambia solo la base del logaritmo). Qui è
l’eccesso dovuto al descrivere $\mathbf{z}$, estratto dalla posterior di un
dato, con il codice comune $p(\mathbf{z})$ invece che con un codice costruito
su quella posterior. Il negativo dell’ELBO si interpreta allora come un costo
di descrizione totale, cioè i nat necessari per descrivere $\mathbf{z}$ più
quelli necessari per ricostruire il dato a partire da $\mathbf{z}$. Questa
interpretazione vale però a una condizione, che la lettura ingenua trascura.

Chi trasmette un $\mathbf{z}$ estratto da $q_\phi(\mathbf{z} \mid \mathbf{x})$
usando il codice $p(\mathbf{z})$ impiega in media
$\mathbb{E}_{q_\phi}[-\log p(\mathbf{z})]$ nat, cioè la divergenza più
l’entropia $H(q_\phi)$. Il costo si riduce alla sola divergenza soltanto se
quei nat di entropia vengono recuperati, usando la casualità dell’estrazione
per trasportare altri bit: è lo schema *bits-back* di Hinton e van Camp
{cite}`hinton1993keeping`. Con un latente continuo occorre anche
discretizzare $\mathbf{z}$ a una precisione fissata, il che aggiunge la stessa
costante ai due termini. Sotto queste condizioni massimizzare l’ELBO equivale a
minimizzare quel costo, e questa è la formulazione del metodo secondo il
principio della *minimum description length*.

Con prior $\mathcal{N}(\mathbf{0}, \mathbf{I})$ e posterior gaussiana a
covarianza diagonale, il secondo termine ha una forma chiusa, e non occorre
stimarlo:

$$
D_{\mathrm{KL}}\!\big(q_\phi(\mathbf{z} \mid \mathbf{x}) \,\|\, p(\mathbf{z})\big)
= \frac{1}{2} \sum_{j=1}^{L}
\Big( \mu_j^2 + \sigma_j^2 - \log \sigma_j^2 - 1 \Big),
$$

dove $\mu_j$ e $\sigma_j^2$ sono la media e la varianza della $j$-esima
componente, prodotte dall’encoder, e $L$ è la dimensione del latente. Il
calcolo si svolge componente per componente, perché $q_\phi$ e $p$ si
fattorizzano. Per una singola componente, con i valori attesi presi rispetto a
$\mathcal{N}(\mu_j, \sigma_j^2)$, si ha

$$
\mathbb{E}\big[\log q - \log p\big]
= -\tfrac12 \log (2\pi\sigma_j^2) - \frac{\mathbb{E}[(z_j - \mu_j)^2]}{2\sigma_j^2}
+ \tfrac12 \log (2\pi) + \frac{\mathbb{E}[z_j^2]}{2},
$$

e poiché $\mathbb{E}[(z_j - \mu_j)^2] = \sigma_j^2$ ed $\mathbb{E}[z_j^2] =
\mu_j^2 + \sigma_j^2$, resta $\tfrac12(\mu_j^2 + \sigma_j^2 - \log \sigma_j^2 -
1)$, che sommato su $j$ dà la formula. Nel codice l’encoder produce $\log
\sigma_j^2$ (`log_var`) invece di $\sigma_j^2$, perché il logaritmo assume
valori su tutta la retta reale e non richiede vincoli di positività. Il termine
si annulla quando $\mu_j = 0$ e $\sigma_j^2 = 1$ per ogni $j$, cioè quando
l’encoder ignora il dato e restituisce il prior. In quel punto il termine
raggiunge il suo minimo, ed è in questo modo che il metodo può fallire.

`````

## Il trucco della riparametrizzazione

Resta un problema di calcolo: se non lo si risolve, niente di tutto questo si
può addestrare in un tempo ragionevole. Nell’ELBO compare un valore atteso
rispetto a $q_\phi(\mathbf{z} \mid \mathbf{x})$, cioè rispetto a una
distribuzione che dipende dai parametri $\phi$ dell’encoder, e il gradiente va
preso rispetto a quegli stessi parametri. L’encoder fornisce una zona, e da
quella zona si estrae un campione: il gradiente, cioè la correzione che deve
tornare all’encoder, riguarda la zona, ma il decoder ha visto soltanto il punto
estratto.

La {doc}`backpropagation </RetiNeurali/backpropagation>` calcola il gradiente
risalendo una catena di funzioni, una derivata alla volta. Un campione estratto
da $q_\phi$, però, non è una funzione derivabile di $\phi$, e la risalita si
ferma lì. Esiste uno stimatore del gradiente che non ha bisogno di attraversare
il campione, detto **stimatore a punteggio** (*score function estimator*), ma
la sua varianza è alta.

Il rimedio è lo stesso che, nella {doc}`sezione sul controllo continuo
</DeepReinforcementLearning/controllo-continuo>`, fa passare il gradiente
attraverso le azioni di SAC: [non elimina il campionamento, ma lo trasforma in
un ingresso del grafo di calcolo]{.pt-matita}, cioè in un rumore
$\boldsymbol{\epsilon}$ la cui distribuzione non dipende da $\phi$
({numref}`fig-riparametrizzazione`).

```{figure} ../figures/riparametrizzazione-il-caso-di-lato.svg
:name: fig-riparametrizzazione
:alt: "Due volte lo stesso grafo, prima e dopo il trucco della riparametrizzazione. In tutti e due i pannelli la catena scende dal dato x all’encoder di parametri phi, alle sue uscite mu e sigma che dicono dove sta la zona e quanto è larga, alla causa nascosta z, al decoder di parametri theta e infine al costo; una corsia di frecce scende, ed è l’andata, e una corsia accanto risale, ed è la correzione. Nel pannello di sinistra, senza il trucco, z è disegnata con il bordo tratteggiato perché viene pescata dalla zona: la corsia che risale parte dal costo, attraversa il decoder e si ferma davanti a z contro un segno di divieto, perché z è uscita a caso. Nel pannello di destra, con il trucco, z è scritta come mu più sigma per epsilon, ed epsilon arriva da un riquadro esterno: è lo scarto, deciso prima, e di phi non sa niente. Lì la corsia che risale non incontra più nessun ostacolo e arriva fino all’encoder. In fondo, la legenda delle due corsie: l’andata e il ritorno, cioè la correzione."
:width: 96%

Lo stesso grafo, prima e dopo il trucco. A sinistra la causa nascosta si estrae
dalla zona proposta dall’encoder, e la correzione, risalendo dal costo, si
ferma lì, perché un numero uscito a caso non ha una derivata rispetto ai
parametri dell’encoder. A destra il caso è stato spostato di lato e si estrae
a parte: la causa nascosta diventa il centro della zona più uno scarto,
allargato quanto la zona è larga. Da quel punto in poi tutti i calcoli sono
derivabili, e la correzione arriva fino ai parametri dell’encoder.
```

`````{tab} Elementare

Giochi a freccette e ti chiedi se, spostando la mira di un centimetro a destra,
il punteggio medio salirebbe o scenderebbe. Il modo più diretto per saperlo è
provare: sposti la mira e tiri altre dieci freccette. Quelle dieci freccette,
però, sono finite dove sono finite anche per effetto del caso, e il punteggio è
cambiato per due motivi mescolati, lo spostamento della mira e la fortuna. Per
separare i due effetti servono migliaia di tiri.

Il trucco consiste nel decidere gli scarti prima di tirare, e nel tenerli
fissi. Stabilisci in anticipo che la prima freccetta cade tre centimetri sopra
il punto di mira, la seconda uno a destra, la terza due sotto, e così via. A
questo punto sposti la mira, e tutte e dieci le freccette si spostano insieme a
lei, rigidamente, perché il loro scarto dal punto di mira è fissato. Il
punteggio cambia soltanto per effetto dello spostamento, e dieci tiri bastano
per vederlo.

La riparametrizzazione fa esattamente questo. Invece di dire
«pesco un punto dalla zona», si dice «prendo uno scarto a caso, poi lo appoggio
dove sta la zona e lo allargo quanto la zona è larga». Il caso resta così
chiuso in un pezzo separato, che non dipende da niente di ciò che vogliamo
correggere, e la strada per le correzioni resta aperta.

Alla domanda iniziale si può rispondere anche in un altro modo: invece di
seguire dove va la freccetta, si tiene conto di quanto era probabile che
finisse dove è finita. Questo metodo funziona, non imbroglia, e si usa quando
gli scarti non si possono decidere prima; la sua mano, però, trema molto di
più, e la differenza si può misurare. Trema un po’ meno se a ogni tiro, prima
di pesarlo, si sottrae il punteggio tipico, così che conti soltanto di quanto
quel tiro è andato meglio o peggio del solito.

Il trucco ha un punto di rottura, che si incontrerà di nuovo con i latenti
fatti di simboli. Gli scarti decisi prima funzionano soltanto se la zona è di
quelle che si possono spostare e allargare, come una nuvola su un piano. Se la
scelta nascosta fosse «quale dei dieci cassetti», non esisterebbe nessuno
scarto da decidere in anticipo, perché fra il cassetto tre e il cassetto
quattro non c’è niente in mezzo, e il trucco non si potrebbe applicare.

`````

`````{tab} Superiore

Il gradiente rispetto a $\theta$ non pone problemi: $\theta$ non compare nella
distribuzione rispetto a cui si prende il valore atteso, e l’operatore di
derivata si può portare dentro il valore atteso. Rispetto a $\phi$, invece, lo
scambio non è lecito:

$$
\nabla_\phi\, \mathbb{E}_{q_\phi(\mathbf{z} \mid \mathbf{x})}[f(\mathbf{z})]
\;\ne\;
\mathbb{E}_{q_\phi(\mathbf{z} \mid \mathbf{x})}[\nabla_\phi f(\mathbf{z})],
$$

dove $f$ è la funzione di cui si prende il valore atteso; i due membri
differiscono perché è la misura stessa a dipendere da $\phi$. Il **trucco della
riparametrizzazione** (*reparameterization trick*), proposto
indipendentemente da Kingma e Welling {cite}`kingma2014auto` e da Rezende,
Mohamed e Wierstra {cite}`rezende2014stochastic`, riscrive la variabile
aleatoria come funzione derivabile di una sorgente di rumore indipendente da
$\phi$. Non furono i primi: Salimans e Knowles {cite}`salimans2013fixed`
avevano già usato una riscrittura simile, ma per apprendere i parametri naturali
di una distribuzione approssimante della famiglia esponenziale e non il latente
di un modello ammortizzato. Lo ricorda la monografia di Kingma e Welling
{cite}`kingma2019introduction`. Nel caso gaussiano la riscrittura è

$$
\mathbf{z} = \boldsymbol{\mu}_\phi(\mathbf{x})
+ \boldsymbol{\sigma}_\phi(\mathbf{x}) \odot \boldsymbol{\epsilon},
\qquad \boldsymbol{\epsilon} \sim \mathcal{N}(\mathbf{0}, \mathbf{I}),
$$

dove $\boldsymbol{\mu}_\phi$ e $\boldsymbol{\sigma}_\phi$ sono le uscite
dell’encoder, $\boldsymbol{\epsilon}$ è la sorgente di rumore e $\odot$ è il
prodotto componente per componente. Il valore atteso è ora preso rispetto a
$p(\boldsymbol{\epsilon})$, che non dipende da $\phi$; l’operatore di derivata
si può portare dentro, e un solo campione basta per ottenere uno
stimatore non distorto del gradiente:

$$
\nabla_\phi\, \mathbb{E}_{q_\phi(\mathbf{z} \mid \mathbf{x})}[f(\mathbf{z})]
= \mathbb{E}_{p(\boldsymbol{\epsilon})}\!\left[
\nabla_{\mathbf{z}} f(\mathbf{z})\, \frac{\partial \mathbf{z}}{\partial \phi}
\right].
$$

Le condizioni sono tre: $\mathbf{z} = g_\phi(\boldsymbol{\epsilon},
\mathbf{x})$ con $g_\phi$ derivabile in $\phi$; una distribuzione di
$\boldsymbol{\epsilon}$ che non dipende da $\phi$; una $f$ derivabile in
$\mathbf{z}$. A queste si aggiunge la regolarità che permette di scambiare
derivata e valore atteso, per la quale basta che la derivata dell'integrando
rispetto a $\phi$ sia dominata. Le condizioni valgono per le famiglie di
posizione e scala, come la gaussiana, e, in una dimensione, per ogni
distribuzione con funzione di ripartizione inversa derivabile, prendendo
$\epsilon$ uniforme su $[0, 1]$. Con una covarianza piena $\boldsymbol{\Sigma}
= \mathbf{C}\mathbf{C}^\top$ si scrive $\mathbf{z} = \boldsymbol{\mu} +
\mathbf{C}\boldsymbol{\epsilon}$. Per una variabile discreta, invece, una
$g_\phi$ derivabile non esiste.

L’identità del gradiente riparametrizzato vale per una $f$ che non dipende da
$\phi$, mentre nell’ELBO l’integrando contiene $-\log q_\phi(\mathbf{z} \mid
\mathbf{x})$, che da $\phi$ dipende direttamente. Il calcolo completo ha allora
un addendo in più, la cui media è $-\mathbb{E}_{q_\phi}[\nabla_\phi \log
q_\phi(\mathbf{z} \mid \mathbf{x})]$, cioè zero, perché l'integrale di $q_\phi$
vale 1 per ogni $\phi$ e la sua derivata è nulla. Trascurando quell’addendo si
ottiene quindi un secondo stimatore, anch’esso non distorto, con una proprietà
notevole: la sua varianza tende a zero man mano che la posterior approssimata
si avvicina a quella vera. Questo stimatore è detto *sticking the landing*
{cite}`roeder2017sticking`.

L’alternativa è lo stimatore a punteggio, $\nabla_\phi \mathbb{E}_{q_\phi}[f] =
\mathbb{E}_{q_\phi}[f(\mathbf{z})\, \nabla_\phi \log q_\phi(\mathbf{z} \mid
\mathbf{x})]$, cioè il gradiente di policy di REINFORCE incontrato nella
{doc}`sezione sul gradiente di
policy </DeepReinforcementLearning/policy-gradient>`. Anche questo stimatore è
non distorto, e ha il vantaggio decisivo di funzionare con variabili discrete,
alle quali la riparametrizzazione non si applica. Di solito, però, ha una
varianza maggiore (non sempre: con una funzione che oscilla rapidamente vale il
contrario), e la differenza si può misurare.

`````

I due metodi si possono confrontare su un caso minimo, in cui la risposta
giusta si conosce in anticipo e i loro risultati si possono controllare. Si
estrae a caso un numero attorno a un centro, che qui vale 2, se ne calcola il
quadrato e ci si chiede di quanto cambierebbe la media di quel quadrato se il
centro si spostasse. La risposta esatta è nota: la media del quadrato vale il
quadrato del centro più uno, dove l’uno è la varianza dell’estrazione.
Spostando di poco il centro, la media cambia quindi del doppio del centro
moltiplicato per lo spostamento. Ad esempio, col centro a 2 la media del
quadrato è $2 \times 2 + 1 = 5$; col centro a 2,01 è $2{,}01 \times 2{,}01 + 1
= 5{,}0401$. Il centro si è mosso di un centesimo e la media di quattro
centesimi, cioè quattro volte tanto: col centro a 2, quindi, la risposta
cercata è 4. Vediamo quanto si avvicinano a questo valore i due metodi, e
soprattutto con quale variabilità.

```python
import torch

torch.manual_seed(0)

# Vogliamo la derivata rispetto a mu di E[z^2] con z ~ N(mu, 1).
# Il valore vero si sa: E[z^2] = mu^2 + 1, quindi la derivata e' 2*mu.
MU, PROVE = 2.0, 200_000

epsilon = torch.randn(PROVE)
z = MU + epsilon                      # gli stessi sorteggi per i due metodi

# 1. si deriva attraverso il sorteggio: z e' mu piu' rumore, quindi d(z^2)/dmu = 2z
riparametrizzato = 2 * z

# 2. non si deriva il sorteggio, si deriva la probabilita' di averlo pescato:
#    per una gaussiana, d(log q)/dmu = z - mu
punteggio = z ** 2 * (z - MU)

# 3. lo stesso punteggio con la migliore linea di base costante, che qui vale
#    E[z^2 (z-mu)^2] / E[(z-mu)^2] = mu^2 + 3: sottrarla non sposta la media
con_base = (z ** 2 - (MU ** 2 + 3)) * (z - MU)

for nome, stima in (("riparametrizzazione", riparametrizzato), ("punteggio", punteggio),
                    ("punteggio con base", con_base)):
    print(f"{nome:>20}: media {stima.mean():6.3f}   "
          f"deviazione standard {stima.std():7.3f}")
print(f"{'valore vero':>20}: {2 * MU:6.3f}")
print(f"\nla varianza del secondo e' {(punteggio.var() / riparametrizzato.var()):.0f} "
      f"volte quella del primo, {(con_base.var() / riparametrizzato.var()):.1f} "
      f"con la linea di base")
```

```text
 riparametrizzazione: media  3.993   deviazione standard   2.000
           punteggio: media  3.974   deviazione standard   9.306
  punteggio con base: media  4.000   deviazione standard   6.165
         valore vero:  4.000

la varianza del secondo e' 22 volte quella del primo, 9.5 con la linea di base
```

Tutti e due i metodi danno in media il valore giusto, 4, e nessuno dei due è
distorto. La differenza sta nella variabilità, che nel secondo metodo è molto
maggiore. Si misura con la deviazione standard, cioè di quanto una singola
risposta oscilla attorno al valore giusto: vale 2,0 per il primo metodo e 9,3
per il secondo. Il rapporto stampato nell’ultima riga riguarda invece le
varianze, che si ottengono elevando al quadrato le deviazioni standard: 9,3 al
quadrato contro 2 al quadrato dà ventidue volte tanto.

A parità di precisione, una varianza ventidue volte maggiore richiede ventidue
volte i campioni. Lo stimatore a punteggio ha però un rimedio classico, la
linea di base del gradiente di policy. Da $f$ si sottrae una costante, che non
sposta la media perché il punteggio $\nabla_\mu \log q$ ha media nulla, e la si
sceglie in modo da rendere minima la varianza (qui vale $\mu^2 + 3$). Con la
linea di base la deviazione standard scende da 9,3 a 6,2, e il rapporto delle
varianze da ventidue a nove e mezzo: la riparametrizzazione resta in vantaggio,
ma di meno. In un addestramento, che usa un solo campione per ciascun dato,
quella varianza si trasforma in rumore nei passi di ottimizzazione. Il rapporto,
infine, non è una costante: quello misurato vale per un quadrato in una
dimensione, e cambia con la funzione e con la dimensione del latente.

## Tutto insieme

A questo punto tutti gli elementi sono disponibili. L’encoder, invece di un
codice, produce due vettori di numeri, le medie e le larghezze della zona; da
questa zona si estrae il codice con la riparametrizzazione; il decoder
ricostruisce il dato; la perdita, infine, è la somma dei due termini, la
perdita di ricostruzione e il costo di descrizione.

```python
import torch
from torch import nn
from torch.nn import functional as F
from sklearn.datasets import load_digits

torch.manual_seed(0)
torch.set_num_threads(1)
X = torch.tensor(load_digits().data / 16.0, dtype=torch.float32)
LATENTE = 8


class VAE(nn.Module):
    def __init__(self):
        super().__init__()
        self.tronco = nn.Sequential(nn.Linear(64, 48), nn.ReLU())
        self.testa = nn.Linear(48, 2 * LATENTE)   # media e log-varianza insieme
        self.decoder = nn.Sequential(nn.Linear(LATENTE, 48), nn.ReLU(),
                                     nn.Linear(48, 64))

    def codifica(self, x):
        return self.testa(self.tronco(x)).chunk(2, dim=1)


vae = VAE()
opt = torch.optim.Adam(vae.parameters(), lr=3e-3)
for passo in range(4000):
    media, log_var = vae.codifica(X)
    # il sorteggio scritto in modo derivabile: rumore fisso, media e scala apprese
    z = media + torch.exp(0.5 * log_var) * torch.randn_like(media)

    ricostruzione = F.binary_cross_entropy_with_logits(
        vae.decoder(z), X, reduction="sum") / len(X)
    costo_descrizione = (-0.5 * (1 + log_var - media ** 2
                                 - log_var.exp()).sum(1)).mean()
    perdita = ricostruzione + costo_descrizione     # cioe' -ELBO

    opt.zero_grad()
    perdita.backward()
    opt.step()

print(f"ricostruzione      {ricostruzione.item():6.1f} nat")
print(f"costo descrizione  {costo_descrizione.item():6.1f} nat")
print(f"ELBO              {-perdita.item():7.1f} nat  "
      f"(log p(x) sta piu' in alto di qui)")
```

```text
ricostruzione        20.2 nat
costo descrizione     3.6 nat
ELBO                -23.8 nat  (log p(x) sta piu' in alto di qui)
```

Il primo risultato è che la ricostruzione è peggiorata: 20,2 nat contro i 16,3
dell’autoencoder, sulle stesse cifre e con la stessa architettura, a parte la
testa dell’encoder, che qui produce anche la varianza. Il peggioramento ha due
ragioni: il decoder riceve un campione della zona proposta e non il suo centro,
e il codice porta meno informazione. Il costo di descrizione, 3,6 nat per
cifra, misura appunto quanta ne porta rispetto al prior. Quei quasi
quattro nat di ricostruzione in più sono la conseguenza della vaghezza che
abbiamo voluto.

L’ultima riga stampata dice che $\log p_\theta(\mathbf{x})$ sta più in alto
dell’ELBO, ma non dice di quanto. Per saperlo si usa il campionamento per
importanza, con l’encoder come proposta e $K$ campioni per cifra: si ottiene
così il limite dell’*importance weighted autoencoder*, che con $K = 1$ coincide
con l’ELBO e al crescere di $K$ sale verso $\log p_\theta(\mathbf{x})$.

```python
import math

# un generatore a parte, cosi' i sorteggi dei blocchi che seguono restano
# quelli di sempre
gen = torch.Generator().manual_seed(1)


def stima_log_p(x, K):
    """log p(x) per importanza: K campioni dalla zona proposta dall'encoder,
    ciascuno pesato per p(x, z) / q(z | x)."""
    with torch.no_grad():
        media, log_var = vae.codifica(x)
        eps = torch.randn(K, *media.shape, generator=gen)
        z = media + torch.exp(0.5 * log_var) * eps
        log_p_x_dato_z = -F.binary_cross_entropy_with_logits(
            vae.decoder(z), x.expand(K, *x.shape), reduction="none").sum(-1)
        # log p(z) - log q(z | x): le costanti con 2*pi si cancellano
        log_peso = (log_p_x_dato_z - 0.5 * (z ** 2).sum(-1)
                    + 0.5 * (eps ** 2).sum(-1) + 0.5 * log_var.sum(-1))
        return torch.logsumexp(log_peso, 0) - math.log(K)


print(f"{'campioni K':>10}   stima di log p(x)")
for K in (1, 10, 100, 1000):
    # cento cifre alla volta, perche' i tensori restino piccoli
    stime = [stima_log_p(X[i:i + 100], K) for i in range(0, len(X), 100)]
    print(f"{K:>10}   {torch.cat(stime).mean().item():8.2f} nat")
```

```text
campioni K   stima di log p(x)
         1     -23.76 nat
        10     -23.52 nat
       100     -23.48 nat
      1000     -23.47 nat
```

Con $K = 1$ la stima è l’ELBO, ricalcolato con estrazioni nuove, e ritrova il
valore dell’addestramento. Con dieci campioni sale di un quarto di nat, e da
cento in su quasi non cambia più. Anche la stima per importanza sta per
difetto, ma il fatto che smetta di salire indica che è ormai vicina a
$\log p_\theta(\mathbf{x})$. Su questo modello, quindi, l’ELBO sta circa tre
decimi di nat sotto la verosimiglianza, su un totale di ventiquattro: il limite
è molto vicino al valore vero, e la zona proposta dall’encoder è vicina alla
posterior vera.
È una proprietà di questo modello piccolo, che usa poche componenti del
latente; con un encoder che approssima male la posterior, il divario cresce.
Vale anche qui la riserva che accompagna tutti i nat del capitolo: su livelli
di grigio continui la verosimiglianza di Bernoulli non è normalizzata, e questo
è il $\log p_\theta(\mathbf{x})$ del modello così come è scritto.

Il modello appena costruito è l’**autoencoder variazionale**, in sigla **VAE**.
L’aggettivo «variazionale» ha qui lo stesso significato che ha nell’inferenza
variazionale: si rinuncia alla risposta esatta e si cerca la migliore fra le
risposte di una forma fissata, che qui sono le gaussiane a covarianza diagonale
proposte dall’encoder. Vediamo ora che cosa si è ottenuto in cambio di quei
quasi quattro nat.

Per generare una cifra nuova si estrae un codice dal prior
$p(\mathbf{z}) = \mathcal{N}(\mathbf{0}, \mathbf{I})$, cioè dalla
distribuzione del codice prima di aver visto un dato, e lo si fa decodificare.

```python
LIVELLI = " .:-=+*#%"


def affianca(*immagini):
    griglie = [(im.reshape(8, 8) * 8).round().long().clamp(0, 8) for im in immagini]
    return "\n".join("   ".join("".join(LIVELLI[i] for i in g[r]) for g in griglie)
                     for r in range(8))


with torch.no_grad():
    # si pesca dal prior N(0, I) e si decodifica
    nuove = torch.sigmoid(vae.decoder(torch.randn(500, LATENTE)))

print("quattro cifre pescate dal prior e decodificate")
print(affianca(*nuove[:4]))
```

```text
quattro cifre pescate dal prior e decodificate
   -#=       -*#+.     .+#**.      *%#=.
  :***.     .##--.     -%#=:      :*=*=
  =*=*.     :%:  .     +%:        .. *-
 .*##*      =%-:-.     +%-         -+#*+
 .*##+.     -#-=*.     :*+=       .*%#+:
 .+=**.     .-.+*.      .+*.       .#:
  --**.      -=#-       :#*        -#
   -#*.      -#=       .*%:        #-
```

Il programma stampa, per ciascun pixel, il livello di grigio medio dichiarato
dal decoder, e non un campione: campionando si otterrebbe un’immagine a sale e
pepe. Una parte della morbidezza che si vede, quindi, dipende dal modo di
disegnare e non soltanto dal modello.

Le cifre non sono perfette: sono grosse, un po’ molli, e davanti a qualcuna si
esita fra due cifre diverse. Conta però la loro origine: vengono da quattro
vettori di otto numeri estratti da una gaussiana fissata in partenza, e da
nient’altro. Per l’autoencoder semplice, invece, una gaussiana si era dovuta
adattare ai codici a cose fatte, sperando che i codici le somigliassero, ed è
lì che si era aperto il buco.

Il metro di paragone usato per l’autoencoder permette di confrontare i due
modelli con dei numeri invece che a occhio. Per questo addestriamo di nuovo
anche l’autoencoder semplice, la classe `Clessidra`, così che i numeri dei due
modelli siano calcolati dallo stesso programma.

```python
class Clessidra(nn.Module):
    def __init__(self):
        super().__init__()
        self.encoder = nn.Sequential(nn.Linear(64, 48), nn.ReLU(),
                                     nn.Linear(48, LATENTE))
        self.decoder = nn.Sequential(nn.Linear(LATENTE, 48), nn.ReLU(),
                                     nn.Linear(48, 64))


torch.manual_seed(0)
ae = Clessidra()
opt = torch.optim.Adam(ae.parameters(), lr=3e-3)
for passo in range(4000):
    perdita_ae = F.binary_cross_entropy_with_logits(
        ae.decoder(ae.encoder(X)), X, reduction="sum") / len(X)
    opt.zero_grad()
    perdita_ae.backward()
    opt.step()


def quanto_e_vuoto(visti, sorteggiati):
    """Di quante spaziature tipiche un codice sorteggiato manca il bersaglio."""
    fra = torch.cdist(visti, visti)
    fra.fill_diagonal_(float("inf"))
    return (torch.cdist(sorteggiati, visti).min(1).values.median()
            / fra.min(1).values.median()).item()


def quanto_somiglia(immagini, veri):
    return torch.cdist(immagini, veri).min(1).values.median().item()


with torch.no_grad():
    codici_ae = ae.encoder(X)
    sorteggiati_ae = codici_ae.mean(0) + codici_ae.std(0) * torch.randn(500, LATENTE)
    media, log_var = vae.codifica(X)
    codici_vae = media + torch.exp(0.5 * log_var) * torch.randn_like(media)
    sorteggiati_vae = torch.randn(500, LATENTE)
    nuove_ae = torch.sigmoid(ae.decoder(sorteggiati_ae))
    # le righe che il VAE usa davvero: costo di descrizione medio sopra 0,05
    usate = (-0.5 * (1 + log_var - media ** 2 - log_var.exp())).mean(0) > 0.05

fra_veri = torch.cdist(X, X)
fra_veri.fill_diagonal_(float("inf"))
print(f"{'':<26}{'buchi nel latente':>18}{'distanza dalle vere':>22}")
print(f"{'cifra vera':<26}{'':>18}{fra_veri.min(1).values.median():>22.2f}")
print(f"{'autoencoder':<26}{quanto_e_vuoto(codici_ae, sorteggiati_ae):>17.1f}x"
      f"{quanto_somiglia(nuove_ae, X):>22.2f}")
print(f"{'autoencoder variazionale':<26}{quanto_e_vuoto(codici_vae, sorteggiati_vae):>17.1f}x"
      f"{quanto_somiglia(nuove, X):>22.2f}")
# lo stesso, sulle sole righe usate: con i campioni delle zone e con i centri
vuoto_usate = quanto_e_vuoto(codici_vae[:, usate], sorteggiati_vae[:, usate])
vuoto_centri = quanto_e_vuoto(media[:, usate], sorteggiati_vae[:, usate])
print(f"{'  sulle righe usate':<26}{vuoto_usate:>17.1f}x")
print(f"{'  solo i centri delle zone':<26}{vuoto_centri:>17.1f}x")

# il metro ha un punto cieco: una media di cifre vere, cioe' una cifra sfocata
# che nessuno ha scritto, sta alle vere piu' vicino di quanto stiano fra loro
etichette = torch.tensor(load_digits().target)
sfocate = torch.stack([X[torch.nonzero(etichette == k % 10).squeeze()]
                       [torch.randperm(150)[:5]].mean(0) for k in range(500)])
print(f"{'media di cinque cifre':<26}{'':>18}{quanto_somiglia(sfocate, X):>22.2f}")
print(f"\nrighe del codice usate dal VAE: {int(usate.sum())} su {LATENTE}")
```

```text
                           buchi nel latente   distanza dalle vere
cifra vera                                                    1.01
autoencoder                             2.2x                  1.62
autoencoder variazionale                1.0x                  1.09
  sulle righe usate                     1.1x
  solo i centri delle zone              1.8x
media di cinque cifre                                         0.98

righe del codice usate dal VAE: 4 su 8
```

I due modelli non sono misurati allo stesso modo. Per il VAE i codici si
estraggono dal prior, fissato in partenza e usato nell’addestramento;
l’autoencoder, invece, non ha un prior, e gli si adatta a cose fatte una
gaussiana diagonale sui codici. Anche i codici di riferimento sono di due tipi:
per l’autoencoder sono le uscite dell’encoder, per il VAE sono campioni delle
zone proposte, perché il suo decoder si è addestrato su quei campioni. I due
modelli, quindi, si misurano in modo diverso perché sono diversi.

La prima colonna descrive la geometria dello spazio latente. Per il VAE, un
codice estratto dal prior cade alla distanza tipica fra due codici che il
decoder ha visto in addestramento; per l’autoencoder la distanza era più del
doppio. Delle otto righe del codice il VAE ne usa quattro, e sulle altre i
campioni delle zone sono campioni del prior, quindi lì il confronto è
favorevole per costruzione; anche sulle sole righe usate, però, il rapporto
resta vicino a 1. Se invece il confronto si fa con i soli
centri delle zone, il rapporto sale a 1,8, più o meno come per l’autoencoder.
A riempire i vuoti, quindi, è soprattutto la larghezza delle zone attorno a
ciascun centro, che il costo di descrizione impedisce di ridurre, più che una
disposizione più fitta dei centri.

La seconda colonna mostra la conseguenza di questa geometria. Una cifra vera
dista 1,01 dalla sua vicina; una cifra generata dal VAE dista 1,09, cioè l’otto
per cento in più; una generata dall’autoencoder dista 1,62, cioè più del
sessanta per cento in più. Con questo metro [un dato generato dal VAE
è vicino alle cifre vere quasi quanto una cifra vera lo è alle
altre]{.pt-matita}, mentre uno generato dall’autoencoder non lo è.

Il metro ha però un punto cieco, che l’ultima riga della tabella mette in
evidenza. La media di cinque cifre vere della stessa classe, cioè una cifra
sfocata che nessuno ha mai scritto, dista 0,98 dalla cifra vera più vicina:
meno di quanto distino fra loro due cifre vere vicine (1,01). La distanza
euclidea favorisce la media, e la media è il difetto tipico di questa
famiglia di modelli. Dalla tabella risulta che il VAE estrae i codici dove il
decoder è già stato, non che le sue cifre siano nitide.

La stessa differenza, osservata mentre si produce invece che a cose fatte, è
quella di {numref}`fig-cammino-latente`.

```{figure} ../figures/cammino-latente.svg
:name: fig-cammino-latente
:alt: "Due riquadri affiancati, ciascuno un piano dei codici con sedici codici disposti in due gruppi. A sinistra, «senza l’alone», i codici sono punti isolati e i due gruppi sono lontani, con un largo vuoto in mezzo; un segnalino cammina in linea retta da un codice del gruppo di sinistra a uno del gruppo di destra e attraversa quel vuoto. A destra, «con l’alone», i gruppi sono più vicini e ogni codice occupa un alone che si sovrappone a quelli dei vicini del suo gruppo, cosicché il segnalino percorre un cammino altrettanto dritto senza mai uscire davvero allo scoperto. Sotto ogni riquadro un profilo misura quanto il punto in cui si trova il segnalino sia terra già battuta: a sinistra la curva crolla a zero a metà strada, a destra scende fino a 0,89 e non tocca mai il fondo. In basso è stampato il minimo dei due cammini: 0,00 a sinistra, 0,89 a destra."
:width: 100%

Lo stesso cammino nei due archivi. La curva sotto ciascun riquadro misura
quanto il punto in cui si trova il segnalino sia terra già battuta: a sinistra
crolla a zero a metà strada, a destra scende appena e non tocca mai il fondo; i
due minimi (0,00 e 0,89) sono stampati in basso a sinistra. Fra i due pannelli
cambiano due cose: a destra i due gruppi sono più vicini, perché il costo di
descrizione li attira verso il centro, e ciascun codice occupa un alone invece
di un punto. I codici sono sedici, su un piano, perché così si possono vedere,
e la soglia che decide che cosa sia «battuto» è scelta a mano: la figura
illustra il meccanismo, ma non è una misura. Nell’esperimento sulle cifre i
codici sono quasi milleottocento in otto dimensioni, e a misurare la differenza
resta soltanto la tabella.
```

## Che cosa il VAE non fa bene

I VAE hanno tre limiti noti: la sfocatura, il collasso della posterior e lo
scarto fra il prior e la distribuzione dei codici. [Tutti e tre derivano dalla
funzione obiettivo stessa, e prolungare l’addestramento non li
elimina]{.pt-matita}.

`````{tab} Elementare

Il primo difetto è che le immagini escono morbide, e addestrare di più non
serve. La pagella con cui si giudica il copista lo punisce senza limite se
dichiara quasi impossibile un quadro che invece esiste: se a un quadro vero
assegna una probabilità di uno su un milione la penalità è enorme, e cresce
ancora man mano che quella probabilità si avvicina a zero. Se invece dichiara
possibile un quadro che non esiste, l’unica conseguenza è che quella
probabilità sprecata viene un po’ a mancare ai quadri veri. Le due penalità non
sono uguali, e per questo al copista conviene abbondare: nel dubbio, dichiara
possibile più di quanto serve. Un copista che copre più del necessario produce
quadri che somigliano un po’ a tutto e a niente in particolare, e sullo schermo
questo appare come sfocatura.

C’è poi una seconda ragione, che secondo alcuni è quella vera. Quando la
stessa scheda può venire da quadri molto diversi, il copista, che deve
dipingerne uno solo, ne dipinge la media, e la media di tanti quadri diversi è
morbida.

Il secondo difetto è che l’archivista può decidere di non scrivere niente. Se
il copista lavora già bene senza scheda, oppure se all’inizio
dell’addestramento la ricostruzione conta poco, la strada più conveniente è la
scheda vuota: il costo di descrizione è zero, e il copista dipinge il quadro
medio. Da quello stato è difficile uscire, perché qualunque ritocco alla scheda
ha un costo immediato e porta un vantaggio solo più tardi. Esistono alcuni
accorgimenti, come far pesare poco la seconda voce all’inizio, oppure
garantire un minimo di informazione per ogni riga della scheda; sono però
rimedi parziali, che non eliminano la causa.

Il terzo difetto riguarda l’archivio guardato nel suo insieme, che non è del
tutto quello promesso. La seconda voce tiene vicina al vocabolario comune ogni
singola scheda, una alla volta, ma niente garantisce che *l’insieme* di tutte
le schede somigli al vocabolario comune, e infatti non gli somiglia del tutto.
Restano zone che il vocabolario dichiara plausibili ma in cui il copista è
stato poco, e le schede pescate in quelle zone danno i disegni deboli.

`````

`````{tab} Superiore

La **sfocatura** deriva dal fatto che massimizzare l’ELBO su tutto l’insieme di
dati equivale a minimizzare $D_{\mathrm{KL}}(q_{\mathcal{D},\phi}(\mathbf{x},
\mathbf{z}) \,\|\, p_\theta(\mathbf{x}, \mathbf{z}))$, dove
$q_{\mathcal{D},\phi}(\mathbf{x}, \mathbf{z}) = p_{\text{dati}}(\mathbf{x})\,
q_\phi(\mathbf{z} \mid \mathbf{x})$ è la congiunta che si ottiene estraendo un
dato vero e poi codificandolo. In questa divergenza la distribuzione dei dati
sta a sinistra. In tale direzione la penalità diverge se il modello assegna una
probabilità quasi nulla dove i dati ci sono, mentre resta moderata se assegna
probabilità dove i dati non ci sono. Il modello ottimale è quindi più
disperso dei dati, e su immagini «più disperso» si traduce in sfocato. È la
spiegazione data da Kingma e Welling {cite}`kingma2019introduction`, i quali
osservano anche che la sfocatura si contrasta rendendo più flessibili la
posterior o il decoder.

A questa causa se ne somma una seconda, che dipende dalla verosimiglianza
scelta. Con $p_\theta(\mathbf{x} \mid \mathbf{z})$ fattorizzata sui pixel,
tutto ciò che $\mathbf{z}$ non determina viene trattato come rumore
indipendente pixel per pixel. La media $\mathbb{E}[\mathbf{x} \mid \mathbf{z}]$
che si disegna è allora una media su tutte le immagini compatibili con quel
codice, e quindi è sfocata per costruzione; se invece di prendere la media si
campiona, si ottiene rumore e non dettaglio. Zhao, Song ed Ermon
{cite}`zhao2017towards` indicano questa seconda causa come quella vera:
mostrano che, in certe condizioni, la sfocatura non deriva dalla massima
verosimiglianza, ma da una $q_\phi$ che associa allo stesso codice immagini
troppo diverse perché una gaussiana fattorizzata possa rappresentarle. Per
questo i VAE più nitidi hanno decoder autoregressivi, latenti gerarchici o
latenti discreti.

Il **collasso della posterior** si innesca perché all’inizio dell’addestramento
il termine di ricostruzione è debole, e
$q_\phi(\mathbf{z} \mid \mathbf{x}) \approx p(\mathbf{z})$ è un equilibrio
stabile da cui è difficile uscire: il costo di descrizione va a zero e il
latente smette di portare informazione.

Nel caso lineare-gaussiano della PCA probabilistica il collasso si può
calcolare. Con $\sigma^2$ fissato, all'ottimo, scegliendo come assi del latente
le direzioni principali, è nulla la colonna di $\mathbf{W}$ che corrisponde a
un autovalore non superiore alla varianza del rumore $\sigma^2$, e la posterior
di quella componente coincide con il prior {cite}`tipping1999probabilistic`. Un
rumore più grande spegne le componenti a partire dalla più debole, e in questo
caso il collasso è l’ottimo globale della verosimiglianza, non un incidente
dell’ottimizzazione. Lucas e colleghi {cite}`lucas2019dont` mostrano che l’ELBO
del VAE lineare non aggiunge massimi locali spuri rispetto alla
verosimiglianza, e che l’analisi lineare resta predittiva anche per VAE
profondi con decoder gaussiano, dove aiuta a spiegare il legame fra la varianza
del rumore di osservazione e il collasso.

Il fenomeno è documentato su testo da Bowman e colleghi
{cite}`bowman2016generating`, che propongono di far crescere lentamente il
peso del termine KL; l’alternativa dei *free bits* {cite}`kingma2016improved`
impone invece un minimo di nat per ogni gruppo di componenti latenti. Il caso
peggiore è quello di un decoder molto espressivo, ad esempio autoregressivo,
che può modellare i dati da solo e rende superfluo il latente.

Resta lo **scarto fra prior e posterior aggregata**. Il termine KL agisce su un
esempio alla volta, e quindi vincola ciascuna $q_\phi(\mathbf{z} \mid
\mathbf{x})$ ma non l’aggregato $q_\phi(\mathbf{z}) =
\mathbb{E}_{p_{\text{dati}}}[q_\phi(\mathbf{z} \mid \mathbf{x})]$. I due non
coincidono {cite}`hoffman2016elbo,rosca2018distribution`, e nello scarto
restano regioni con massa apprezzabile sotto il prior che il decoder ha
visitato poco: campionando in quelle regioni si ottengono i risultati deboli.
Si tratta di un limite del metodo e non di un difetto di implementazione; la
sezione su Stable Diffusion, nel capitolo sui modelli di diffusione, mostra
come lo si aggiri in pratica senza risolverlo.

Gli esperimenti sulle cifre contengono una semplificazione. La verosimiglianza
usata è una Bernoulli per pixel applicata a livelli di grigio continui: è la
scelta consueta su questi dati, ma non è una densità normalizzata su $[0,1]$,
e il numero stampato come ELBO è quindi un ELBO rispetto a quel modello e non
rispetto a una densità propria. La correzione esiste e si chiama Bernoulli
continua {cite}`loaizaganem2019continuous`: i suoi autori misurano che
applicarla cambia i punteggi e rende i campioni più nitidi, cioè interviene
anche sulla sfocatura. Il confronto fra autoencoder e VAE resta valido, perché
i due modelli sono addestrati con la stessa verosimiglianza; non lo è invece il
valore assoluto dei nat.

`````

Per questi tre difetti, quando si vogliono generare immagini servono altre due
famiglie di modelli, ciascuna con il suo capitolo. Gli stessi difetti spiegano
però perché il VAE, dentro quelle due famiglie, continua a essere usato: gli si
affida un compito diverso, sul quale i tre difetti non incidono, e la sezione
sul latente che si usa spiega quale.

`````{tab} Elementare

```{admonition} Da ricordare
:class: important
- Si cambia domanda: invece di chiedersi se la copia somiglia all’originale,
  ci si chiede quanto era probabile che uscisse proprio questo dato. La regola
  che mancava non si aggiunge, perché nasce dal tentativo di rispondere.
- Quel calcolo non si può fare, e non basta tirare a sorte: quasi tutte le
  cause sorteggiate a caso spiegano il dato malissimo, e con quaranta numeri
  nascosti un solo sorteggio su centomila pesa per un terzo del totale.
- Si chiede allora all’archivista, che ha il dato sotto gli occhi, dove
  conviene guardare. Si ottiene una stima prudente, sicuramente più bassa del
  vero, e il divario misura esattamente quanto il consiglio è impreciso.
  Spingere in alto la stima migliora, quasi sempre, il modello e il consiglio
  insieme.
- La stima ha due voci, tutte e due costi che la abbassano: quanto male si
  ricostruisce il quadro, e quanto costa scrivere la scheda rispetto a un
  vocabolario comune deciso prima. È la seconda voce a riempire i buchi.
- Per addestrare i due bisogna decidere gli scarti prima: si sorteggia uno
  scarto e lo si appoggia sulla zona proposta, così le correzioni possono
  tornare indietro. L’altro modo, che tiene conto di quanto era probabile
  pescare quel punto, funziona e non imbroglia, ma ha la mano molto meno ferma:
  in questo esempio la differenza è di ventidue volte, e di nove e mezzo se a
  ogni tiro si sottrae il punteggio di riferimento più adatto.
- Il risultato: le cifre create dal nulla sono grosse e molli, e davanti a
  qualcuna si esita fra due cifre, ma non partono da nessun quadro esistente;
  e un codice sorteggiato cade dove il copista è già stato. In cambio la
  ricostruzione è un po’ peggiore, e restano tre difetti veri: le immagini
  escono morbide, l’archivista può decidere di non scrivere niente, e
  l’archivio nel suo insieme non è del tutto quello promesso.
```

`````

`````{tab} Superiore

```{admonition} Da ricordare
:class: important
- Vale l’identità esatta $\log p_\theta(\mathbf{x}) =
  \mathcal{E}_{\theta,\phi}(\mathbf{x}) + D_{\mathrm{KL}}(q_\phi(\mathbf{z}
  \mid \mathbf{x}) \,\|\, p_\theta(\mathbf{z} \mid \mathbf{x}))$. L’ELBO è un
  limite inferiore, e il divario coincide con l’errore della posterior
  approssimata: massimizzare l’ELBO migliora insieme il modello e l’encoder. A
  modello addestrato il divario si stima con il limite IWAE, e sulle cifre del
  capitolo vale circa 0,3 nat.
- Forma operativa:
  $\mathcal{E} = \mathbb{E}_{q_\phi}[\log p_\theta(\mathbf{x} \mid \mathbf{z})]
  {} - D_{\mathrm{KL}}(q_\phi(\mathbf{z} \mid \mathbf{x}) \,\|\, p(\mathbf{z}))$.
  Con prior $\mathcal{N}(\mathbf{0}, \mathbf{I})$ e posterior gaussiana
  diagonale il secondo termine è in forma chiusa e si annulla se e solo se
  l’encoder restituisce il prior. Mediato sui dati vale
  $I_q(\mathbf{x}; \mathbf{z}) + D_{\mathrm{KL}}(q_\phi(\mathbf{z}) \,\|\,
  p(\mathbf{z}))$: avvicina l’aggregato al prior e insieme penalizza
  l’informazione che il codice porta sul dato.
- La stima Monte Carlo dal prior è non distorta ma inservibile: la sua versione
  logaritmica è distorta verso il basso per la disuguaglianza di Jensen, e in
  40 dimensioni sbaglia di 10 nat con $10^5$ campioni.
- La riparametrizzazione {cite}`kingma2014auto,rezende2014stochastic` scrive
  $\mathbf{z} = \boldsymbol{\mu}_\phi + \boldsymbol{\sigma}_\phi \odot
  \boldsymbol{\epsilon}$ con $\boldsymbol{\epsilon} \sim
  \mathcal{N}(\mathbf{0}, \mathbf{I})$, e porta così la casualità fuori dal
  grafo delle derivate. Nell’esempio ha una varianza 22 volte minore di quella
  dello stimatore a punteggio (REINFORCE), e 9,5 volte minore se a quest’ultimo
  si sottrae la migliore linea di base costante. Lo stimatore a punteggio,
  però, si applica anche ai latenti discreti, dove la riparametrizzazione non
  si può usare.
- I limiti strutturali sono la sfocatura (dovuta alla direzione della KL
  secondo Kingma e Welling, al decoder fattorizzato che restituisce la media
  secondo Zhao e colleghi), il collasso della posterior
  {cite}`bowman2016generating,kingma2016improved`, che nel caso
  lineare-gaussiano con $\sigma^2$ fissato è l’ottimo per ogni componente con
  autovalore non superiore a $\sigma^2$, e lo scarto fra prior e posterior
  aggregata {cite}`hoffman2016elbo,rosca2018distribution`.
```

`````

Il risultato è un modello che comprime e che sa anche generare dati nuovi.
La sezione sul {doc}`latente che si usa </ModelliLatenti/il-latente-che-si-usa>`
smette di guardarlo dall’interno e ne studia l’uso: che cosa succede quando si
dà più peso al costo di descrizione, che cosa succede se il codice è fatto di
simboli invece che di numeri, e in quali capitoli questo modello è all’opera,
a volte prima ancora di essere stato presentato.
