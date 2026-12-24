---
titolo_ricerca: "Distribution shift: quando i dati cambiano nel tempo"
descrizione: "Che cosa succede a un modello quando i dati cambiano: l'ipotesi di
  distribuzione fissa, i tipi di cambiamento, perché la validazione non basta e
  i rimedi."
---
# Quando i dati cambiano

Nel 2008 Google lanciò un servizio dal nome ambizioso, **Google Flu Trends**.
L'idea, presentata anche sulle pagine di *Nature*, era elegante: chi pensa di
avere la febbre corre a cercare in rete "sintomi influenza" o "febbre alta
rimedi", e quindi contando queste ricerche si poteva stimare la diffusione
dell'influenza negli Stati Uniti quasi in tempo reale. La stima arrivava con
una o due settimane di anticipo rispetto ai CDC, l'ente federale che raccoglie
i dati forniti dai medici.

Per qualche anno il servizio funzionò, e divenne il simbolo di una promessa che
in quel periodo si sentiva ripetere ovunque: poiché ogni azione lascia una
traccia in rete, non serve più condurre sondaggi lenti e costosi, e basta
leggere i dati che la rete produce già.

Poi arrivò l'inverno 2012–2013. Nel febbraio 2013 Google Flu Trends stimava una
quota di visite mediche per sintomi influenzali più che doppia rispetto a
quella registrata dai CDC, e non si trattava di un errore isolato: tra
l'agosto 2011 e il settembre 2013 il servizio aveva sovrastimato l'influenza in
100 delle 108 settimane. Nel 2014 un gruppo di ricercatori pubblicò su
*Science* un'analisi del fallimento con un titolo diventato proverbiale, *The
Parable of Google Flu* (la "parabola" nel senso di racconto che ammonisce
{cite}`lazer2014parable`). Nell'agosto 2015 Google chiuse il servizio.

Che cosa era andato storto? Gli autori dell'articolo su *Science* indicano due
cause, e solo la seconda è un invecchiamento del modello. La prima era
presente fin dall'inizio, nel modo in cui il modello era stato costruito. I
termini di ricerca erano stati scelti fra cinquanta milioni di candidati,
tenendo quelli che seguivano meglio 1152 rilevazioni settimanali dei CDC, e
molti di questi seguivano l'inverno più che l'influenza. Secondo gli autori la
versione iniziale era in parte un rilevatore di influenza e in parte un
rilevatore d'inverno, tanto che nel 2009 non vide arrivare la pandemia di
H1N1, che si presentò fuori stagione. In seguito l'algoritmo fu corretto.

La seconda causa è il tempo. Il modo in cui le persone cercavano in rete era
cambiato, e Google stessa aggiornava il suo motore di ricerca. Nel giugno 2011,
ad esempio, annunciò di aver modificato i risultati per proporre altri termini
da cercare (a chi si informava sull'influenza suggeriva di cercarne le cure);
nel febbraio 2012 annunciò che il motore rispondeva alle ricerche sui sintomi
con le diagnosi possibili (a chi cercava «febbre» o «tosse» proponeva
l'influenza).

Le due modifiche spingevano verso l'influenza anche chi stava benissimo, e gli
autori giudicano plausibile che abbiano fatto aumentare le ricerche
sull'argomento: il modello, che contava quelle ricerche, le avrebbe
interpretate come malati in più. Nell'inverno 2012–2013 si aggiunsero i
giornali, che parlavano di epidemia, e molte persone cercavano informazioni
per curiosità e non perché avessero la febbre. In definitiva il modello era
stato addestrato sul mondo di qualche anno prima, e continuava a interpretare
il presente con i criteri di allora.

La domanda, allora, è che cosa succede a un modello quando i dati che incontra
non somigliano più a quelli su cui è stato addestrato.

## L'ipotesi nascosta: che la distribuzione non cambi

L'intero procedimento dell'apprendimento supervisionato, con le sue fasi di
addestramento, validazione e test, si basa su un'ipotesi che di solito non
viene dichiarata. L'ipotesi è che i dati su cui il modello è addestrato e
quelli che incontrerà in seguito siano estratti dalla stessa distribuzione, e
che ogni esempio sia estratto indipendentemente dagli altri. È l’**ipotesi
i.i.d.** (*indipendenti e identicamente distribuiti*). Finché l'ipotesi vale,
l'errore misurato sugli esempi di test è una stima dell'errore che il modello
commetterà sugli esempi futuri; ma nessuna legge garantisce che il mondo
continui a rispettarla.

`````{tab} Elementare

Un sondaggio elettorale intervista mille persone e prevede il voto di milioni
di elettori. Ci riesce solo perché le mille persone sono scelte in modo da
*somigliare* ai milioni. Anche l'addestramento, la validazione e il test sono,
in fondo, un sondaggio: si pescano esempi da un'urna e si contano, confidando
che l'urna di domani sia la stessa di oggi.

Se in un'urna ben mescolata il 30% delle palline è rosso, in una manciata di
cento palline ne troverai più o meno trenta rosse: la manciata rappresenta
l'urna intera. Ma se stanotte qualcuno sostituisce metà delle palline, [la
manciata pescata ieri non dice più nulla sull'urna di oggi]{.pt-matita}. È ciò
che è successo a Google Flu Trends: l'urna (il modo in cui le persone
usano un motore di ricerca) era cambiata, e nessuno ne aveva informato il
modello.

Perché la manciata rappresenti l'urna serve anche un'altra condizione, che
riguarda il momento in cui si sceglie la domanda. Se la domanda «Quante
rosse?» si stabilisce prima di pescare, la risposta della manciata vale per
l'urna; se si stabilisce dopo, non vale più. Chi pesca cento palline e poi
cerca, fra mille domande possibili, quella a cui le cento palline rispondono
nel modo più vistoso, ha scelto una domanda su misura per la manciata: la
risposta a quella domanda non dice niente sull'urna intera.

È l'overfitting, visto dalla parte dell'urna, ed è anche la prima delle due
cause del fallimento di Google Flu Trends, che aveva scelto i suoi termini di
ricerca fra cinquanta milioni guardando quali seguivano meglio le rilevazioni
dei CDC già raccolte. Anche la difesa è quella dell'overfitting: tenere corto
l'elenco delle domande che ci si concede, e fissarlo prima di pescare.

L'urna ha anche un nome tecnico. La distribuzione di una grandezza dice con
quale frequenza si presenta ciascun valore: ad esempio, le palline rosse al 30%
e le altre al 70% *sono* la distribuzione dei colori in quell'urna. Dire che la
distribuzione degli input è cambiata equivale quindi a dire che l'urna non è
più la stessa. Un'urna, poi, può cambiare in più di un modo: si possono
mettere dentro palline diverse, si può cambiare la frequenza con cui la
risposta giusta è l'una o l'altra, oppure si può cambiare il significato del
colore di una pallina.

`````

`````{tab} Superiore

In termini formali, assumiamo che le coppie $(\mathbf{x}^{(i)}, y^{(i)})$ del
training set e quelle che il modello vedrà in produzione siano estratte in modo
indipendente e identicamente distribuito (i.i.d.) da un'unica distribuzione
congiunta $P(\mathbf{x}, y)$. Sotto questa ipotesi, per la legge dei grandi
numeri, l'errore misurato sul campione converge all'errore atteso di qualunque
modello *fissato in anticipo*. Perché la stessa garanzia valga anche per il
modello scelto minimizzando l'errore sui dati occorre una condizione in più:
la classe di ipotesi deve avere capacità limitata. È la cosiddetta convergenza
*uniforme*, che la {doc}`teoria dell'apprendimento
</TeoriaApprendimento/overview>` tratta per esteso.

La condizione è lo stesso controllo della complessità incontrato con
l'overfitting, e l'overfitting è proprio il controesempio di quella garanzia:
se la capacità non è limitata, l'errore sul campione si può azzerare senza che
questo dica più nulla sull'errore atteso. Quando invece valgono entrambe le
condizioni, il campionamento i.i.d. e la capacità limitata, [minimizzare la
loss empirica approssima bene la minimizzazione del rischio vero]{.pt-matita}.

Se le due distribuzioni differiscono, $P_{\text{train}}(\mathbf{x}, y) \neq
P_{\text{prod}}(\mathbf{x}, y)$, dove $P_{\text{prod}}$ è la distribuzione che
il modello incontra in produzione, si parla di **dataset shift**
{cite}`quinonero2009dataset`. In questo caso le garanzie non valgono più: il
minimo della loss sotto $P_{\text{train}}$ non è più, in generale, un buon
punto sotto $P_{\text{prod}}$. La congiunta si può scrivere in due modi,

$$
P(\mathbf{x}, y) = P(y \mid \mathbf{x})\, P(\mathbf{x}) = P(\mathbf{x} \mid y)\, P(y),
$$

dove $P(\mathbf{x})$ è la distribuzione degli input, $P(y)$ quella delle
etichette, $P(y \mid \mathbf{x})$ la relazione fra input ed etichetta che il
modello cerca di apprendere, e $P(\mathbf{x} \mid y)$ descrive come si
presentano gli input di ciascuna classe. Si noti che i fattori non possono
cambiare in modo indipendente l'uno dall'altro: se $P(y \mid \mathbf{x})$
resta ferma, un cambiamento di $P(\mathbf{x})$ cambia in generale anche
$P(y)$. Le famiglie di shift si distinguono quindi in base a quale
distribuzione condizionata resta ferma.

`````

## Tre modi in cui il mondo cambia

I cambiamenti non sono tutti uguali: conta quale parte della distribuzione
congiunta è cambiata, perché da questo dipende che cosa si può correggere senza
raccogliere etichette nuove. Le famiglie più usate sono tre, *covariate
shift*, *label shift* (o *prior probability shift*) e *concept shift*, nella
classificazione di Moreno-Torres e coautori {cite}`morenotorres2012unifying`.

La {numref}`fig-distribution-shift` mostra il caso più semplice da
visualizzare. Le due curve sono le densità di una stessa caratteristica (i
metri quadri, l'età, il numero di ricerche) nei dati di addestramento e in
quelli di produzione: sull'asse orizzontale ci sono i valori, su quello
verticale la frequenza con cui ciascun valore si presenta. Poiché le curve
sono sfalsate, i valori frequenti in addestramento non coincidono con quelli
frequenti in produzione, e il modello viene interrogato dove ha visto pochi
esempi.

```{figure} ../figures/distribution-shift.svg
:name: fig-distribution-shift
:alt: Due curve a campana sfalsate lungo l'asse degli input, una per i dati di addestramento e una spostata a destra per i dati in produzione; una linea tratteggiata indica il punto dove il modello è tarato, lontano dal grosso dei dati nuovi.
:width: 85%

Due distribuzioni a confronto: la curva dei dati di addestramento e quella dei
dati che il modello incontra una volta al lavoro. La linea tratteggiata segna il
valore attorno a cui il modello è tarato, cioè dove i dati di ieri si
addensavano; i dati di oggi cadono in gran parte altrove, dove non
ha quasi mai visto esempi.
```

`````{tab} Elementare

Il primo modo è che cambino le domande, cioè gli input che arrivano al modello
(*covariate shift*). Un'app che riconosce le piante, ad esempio, è stata
addestrata su foto scattate d'estate e viene usata d'inverno, con la luce
bassa, i rami spogli e la neve sullo sfondo. Le foto che arrivano sono diverse
da quelle viste durante l'addestramento, ma un abete resta un abete.

La *regola* che collega la foto alla risposta non è cambiata; è cambiato il
tipo di foto che arriva. Davanti a un ramo spoglio nella neve l'app dà
comunque una risposta, ma la dà su un caso che d'estate non poteva
incontrare, cioè fuori dall'esperienza su cui è stata addestrata.

Il secondo modo è che cambino le proporzioni delle risposte (*label shift*).
Un modello aiuta a diagnosticare una malattia che, all'epoca del suo
addestramento, colpiva una persona su mille. Poi arriva un'epidemia, e i malati
diventano uno su cinquanta. I sintomi della malattia sono identici a prima;
cambia soltanto *quanto spesso* la risposta giusta è «positivo».

Se i sintomi sono gli stessi, perché il modello dovrebbe sbagliare? Perché,
senza che nessuno se ne accorga, la rarità della malattia è entrata nel suo
giudizio. Un modello che ha imparato in un mondo in cui i malati sono uno su
mille ha imparato anche che rispondere «sano» conviene: è la risposta giusta
999 volte su 1000, e per convincerlo del contrario servono sintomi molto
chiari. Davanti a un caso dubbio, quindi, resterà prudente e risponderà
«sano». Ieri era la scelta giusta, ma oggi che i malati sono venti volte tanti
è quella sbagliata.

Il terzo modo è che cambi la regola stessa (*concept shift*). Un esempio è lo
spam. Le stesse parole ("offerta", "clicca qui", "solo per oggi") che nel 2005
segnalavano una truffa oggi arrivano da negozi legittimi, e intanto i
truffatori hanno imparato a scrivere come una banca. Qui cambiano le domande, e
cambia anche la *risposta giusta alla stessa domanda*. Nel caso dello spam il
cambiamento ha richiesto anni; altrove la regola cambia da un giorno
all'altro, ad esempio quando una legge nuova stabilisce che cosa conta come
transazione sospetta. È il caso più insidioso, perché [nessuna quantità di dati
vecchi può insegnare una regola nuova]{.pt-matita}.

Nella realtà i tre cambiamenti non arrivano uno alla volta e ben separati.
L'inverno porta insieme foto più scure e più abeti che margherite, cioè
domande diverse e proporzioni diverse nello stesso momento. Guardando soltanto
i dati in arrivo è difficile capire quale dei tre cambiamenti pesi di più. Per
sapere se l'app ha sbagliato, infatti, qualcuno deve guardare la foto e dire
che pianta era, e quel qualcuno arriva tardi, oppure non arriva affatto.

`````

`````{tab} Superiore

Con le due fattorizzazioni della congiunta, le tre famiglie si scrivono così
{cite}`morenotorres2012unifying`:

- **Covariate shift**: cambia $P(\mathbf{x})$, mentre $P(y \mid
  \mathbf{x})$ resta invariata. Le foto invernali hanno una distribuzione
  diversa da quelle estive, ma la corrispondenza immagine $\to$ specie è la
  stessa. È il caso della figura: il modello è accurato dove
  $p_{\text{train}}(\mathbf{x})$ è alta, e viene interrogato dove è quasi
  nulla, cioè estrapola.
- **Label shift** (o *prior probability shift*): cambia $P(y)$, mentre
  $P(\mathbf{x} \mid y)$ resta invariata. La malattia si presenta con gli
  stessi sintomi di prima, ma la sua prevalenza è diversa. Un classificatore
  bayesiano che usa ancora il *prior* vecchio produce probabilità a posteriori
  sistematicamente distorte.
- **Concept shift**: cambia $P(y \mid \mathbf{x})$ mentre $P(\mathbf{x})$
  resta ferma (oppure cambia $P(\mathbf{x} \mid y)$ mentre $P(y)$ resta
  ferma, quando $y$ causa $\mathbf{x}$). A spostarsi è la relazione stessa fra
  input ed etichetta, in modo graduale (i gusti musicali) o improvviso (una
  nuova legge cambia che cosa è "transazione sospetta"). Nella letteratura sui
  flussi di dati questo caso si chiama *real concept drift*, mentre *concept
  drift* senza aggettivi indica di solito qualunque cambiamento della
  congiunta nel tempo {cite}`gama2014survey`.

[Ciascuna famiglia è un'ipotesi sul legame fra le due distribuzioni, e senza
alcuna ipotesi non si impara niente]{.pt-matita}. Se ad esempio le etichette
si capovolgessero a parità di $P(\mathbf{x})$, nessun dato di addestramento
potrebbe rivelarlo. Il covariate shift è l'ipotesi naturale quando
$\mathbf{x}$ causa $y$ (le caratteristiche di una casa determinano il prezzo);
il label shift lo è quando $y$ causa $\mathbf{x}$ (la malattia produce i
sintomi).

Nella pratica le tre forme si presentano mescolate, e stabilire quale prevalga
a partire dai soli dati è un problema difficile, spesso mal posto se le
etichette nuove tardano ad arrivare. Questa classificazione, poi, non esaurisce
i casi possibili: se ad esempio cambiano insieme $P(\mathbf{x})$ e
$P(y \mid \mathbf{x})$, il cambiamento non rientra in nessuna delle tre famiglie
{cite}`morenotorres2012unifying`.

`````

## Perché la validazione classica non protegge

Il validation set, il test set tenuto da parte e la cross-validation, presentati
in {doc}`Overfitting e validazione <overfitting-validazione>`, restano
necessari, ma hanno un punto cieco: estraggono i loro esempi dallo stesso
passato da cui proviene il training set. Per questo stimano l'errore sotto la
distribuzione di addestramento, e non sotto quella che il modello incontrerà in
seguito.

`````{tab} Elementare

L'insieme di addestramento, quello di validazione e quello di test sono tre
ritagli della *stessa fotografia*. Se la fotografia invecchia, [invecchiano
tutti e tre insieme, e i loro voti restano alti mentre il modello, nel mondo
reale, comincia a sbagliare]{.pt-matita}. È come guidare guardando lo
specchietto retrovisore: mostra benissimo la strada già percorsa, ma non la
curva che sta arrivando.

Google Flu Trends andava bene sui dati di validazione, che venivano dal
passato come quelli di addestramento. Quel voto misurava quanto il modello
seguisse bene il passato, e non quanto avrebbe retto a un'altra stagione o a
un altro modo di cercare; fra i termini scelti, del resto, ce n'erano alcuni
legati all'inverno più che all'influenza. In generale, la validazione risponde
alla domanda "quanto sbaglierò su dati *come questi*?", e non alla domanda
"quanto sbaglierò *domani*?".

C'è però un modo per avvicinare la validazione alla seconda domanda, e si può
usare ogni volta che i dati portano una data: invece di dividerli a caso, li si
divide nel tempo. Il modello, ad esempio, studia sui dati da gennaio a ottobre
e viene interrogato su quelli di novembre e dicembre, che al momento
dell'addestramento erano il futuro.

Se il modello peggiora già su quei due mesi, è un segnale serio che peggiorerà
anche nel mondo reale, a meno che la finestra scelta abbia una stagionalità
propria, come le feste di dicembre. Se invece non peggiora, non è una garanzia,
ma è un indizio molto migliore di quello che dà un rimescolamento dei dati, che
gli lascia sbirciare il domani.

`````

`````{tab} Superiore

La stima di validazione approssima $\mathbb{E}_{(\mathbf{x},y)\sim
P_{\text{train}}}\!\left[\ell\big(f_\theta(\mathbf{x}), y\big)\right]$, cioè un
valore atteso sotto la distribuzione di addestramento. Se la distribuzione
operativa è un'altra, [questo numero non vincola l'errore reale senza
un'ipotesi sulla distanza fra le due distribuzioni]{.pt-matita}: può restare
ottimo mentre l'errore sotto $P_{\text{prod}}$ diverge.

Con dati temporali il problema si aggrava. La cross-validation con
rimescolamento distrugge l'ordine cronologico e permette al modello di "vedere
il futuro" dei fold di validazione, una forma di *leakage* temporale che rende
le stime troppo ottimistiche. La verifica più onesta è lo **split temporale**,
che consiste nell'addestrare sul passato e validare sul futuro relativo (ad
esempio, addestrare su gennaio–ottobre e validare su novembre–dicembre).

Se lo split temporale si ripete su più tagli successivi, spostando ogni volta
in avanti l'istante che separa addestramento e validazione, si ottiene la
**validazione a origine mobile** (*rolling origin*), implementata in
scikit-learn da `TimeSeriesSplit`. Quando le prestazioni peggiorano già lì, è
probabile che peggiorino anche in produzione, salvo effetti stagionali propri
della finestra; quando non peggiorano, il risultato non è una garanzia, ma
soltanto un indizio migliore di quello che dà la cross-validation con
rimescolamento.

`````

## Rimedi onesti

Nessun algoritmo rende un modello immune al passare del tempo, e i rimedi più
usati sono pratiche operative prima che strumenti matematici. Sono tre:

1. **Monitoraggio** del modello in produzione, cioè mentre lavora su dati reali
   e con utenti reali. Il modello va sorvegliato: nel tempo si confrontano la
   distribuzione degli input, quella delle predizioni e, appena le etichette
   arrivano, l'errore effettivo, che si misura con gli strumenti descritti in
   {doc}`Sorvegliare un modello vivo </MLOps/monitoring-e-drift>`.
2. **Riaddestramento** (*retraining*) periodico su dati recenti, in modo che la
   distribuzione di addestramento segua quella di produzione.
3. **Valutazione su dati successivi** all'addestramento, raccolti dopo che
   il modello è stato fissato, e non su un'altra porzione dei dati di partenza.

`````{tab} Elementare

Un modello in produzione è come la bilancia di un banco del mercato, che per
legge va ritarata periodicamente: con l'uso e con il tempo tutte le bilance si
starano, ed è meglio accorgersene prima del cliente. In pratica si tengono
d'occhio le domande, le uscite e, appena si scopre la risposta giusta, gli
errori veri.

Un filtro antispam, ad esempio, riceveva email lunghe in media 80 parole, e ora
ne arrivano da 200: è un campanello d'allarme sulle domande. Se ieri il filtro
segnalava come spam il 20% dei messaggi e oggi ne segnala il 45%, qualcosa è
cambiato, nel mondo o nel modello. Se gli utenti ripescano dal cestino molte
delle email segnalate, gli errori veri stanno aumentando, e questa volta lo si
osserva direttamente.

Per correggere un campione che non somiglia alla popolazione si può usare un
procedimento che gli istituti di sondaggi applicano da sempre, la
**ripesatura**. Supponiamo che il campione di mille persone ne
contenga 50 sotto i trent'anni, pari al 5%, mentre nel paese quella fascia
d'età rappresenta il 20%, quattro volte tanto. Allora ogni giovane intervistato
viene contato quattro volte (20 diviso 5), e chi appartiene a una fascia
sovrarappresentata conta meno di una persona intera. Non si torna a
intervistare nessuno: cambia soltanto il peso che ogni risposta ha nella media
finale, e il risultato torna a somigliare al paese invece che al campione.

La stessa ripesatura corregge anche il caso della malattia diventata comune, in
cui i malati erano uno su mille e adesso sono uno su cinquanta: ogni malato fra
gli esempi raccolti prima dell'epidemia conta venti volte.

[La ripesatura, però, corregge un solo difetto, quello di aver intervistato le
persone sbagliate]{.pt-matita}. Se nel frattempo le persone hanno cambiato
idea, i giovani del campione hanno espresso le opinioni di allora, e
moltiplicare per quattro una risposta vecchia dà solo una risposta vecchia
contata quattro volte.

Se poi sotto i trent'anni non è stato intervistato nessuno, nessun peso può
rimediare, perché qualunque numero moltiplicato per zero fa zero. Di quella
fascia il sondaggio non sa niente, e nessun calcolo può inventare le interviste
che non sono state fatte.

Il caso più ingannevole sta fra questi due. Se gli intervistati sotto i
trent'anni sono due invece di cinquanta, quei due devono rappresentare il 20%
del paese, e ciascuno conta cento volte: basta che uno dei due cambi idea
perché un partito perda dieci punti. Il calcolo resta corretto, ma il
risultato diventa instabile. E le fasce quasi vuote si moltiplicano appena si
ripesa per più caratteristiche insieme (età, regione, titolo di studio e
reddito), perché ogni combinazione diventa una fascia a sé, più stretta, in
cui finiscono meno persone.

Un modello, infine, può anche rinunciare a rispondere. Davanti a un caso che
non somiglia a nulla di ciò che ha già visto, è meglio che dica "non lo so,
decida un umano" piuttosto che dare una risposta sicura e sbagliata.

`````

`````{tab} Superiore

Sul versante algoritmico, il rimedio classico per il *covariate shift* puro è
l’**importance weighting**: si ripesa la loss di training in modo che gli
esempi frequenti in produzione ma rari in addestramento contino di più,

$$
\mathcal{L}_w(\theta) = \frac{1}{m} \sum_{i=1}^{m}
w\big(\mathbf{x}^{(i)}\big)\,
\ell\big(f_\theta(\mathbf{x}^{(i)}),\, y^{(i)}\big),
\qquad
w(\mathbf{x}) = \frac{p_{\text{prod}}(\mathbf{x})}{p_{\text{train}}(\mathbf{x})},
$$

dove $w(\mathbf{x})$ è il rapporto tra la densità degli input in produzione e
quella in addestramento, e $m$ è il numero di esempi. La correzione funziona
grazie a un cambio di misura: per ogni $\theta$ fissato,

$$
\mathbb{E}_{P_{\text{prod}}}\big[\ell(f_\theta(\mathbf{x}),y)\big]
= \iint \ell\;p_{\text{prod}}(y\mid\mathbf{x})\,\frac{p_{\text{prod}}(\mathbf{x})}{p_{\text{train}}(\mathbf{x})}\,p_{\text{train}}(\mathbf{x})\,d\mathbf{x}\,dy
= \mathbb{E}_{P_{\text{train}}}\big[w(\mathbf{x})\,\ell(f_\theta(\mathbf{x}),y)\big],
$$

dove l'ultimo passaggio usa l'ipotesi di covariate shift,
$p_{\text{prod}}(y\mid\mathbf{x}) =
p_{\text{train}}(y\mid\mathbf{x})$, e la divisione richiede che sia
$p_{\text{train}}(\mathbf{x}) > 0$ dovunque $p_{\text{prod}}(\mathbf{x}) > 0$.
In altri termini, il supporto della distribuzione di produzione deve essere
contenuto in quello della distribuzione di addestramento: dove il supporto di
addestramento manca, nessun peso può inventare esempi mai raccolti. Ne segue
che $\mathcal{L}_w(\theta)$ è una stima corretta del rischio in produzione per
ogni $\theta$. Se inoltre la classe di ipotesi ha capacità limitata e i pesi
hanno varianza finita sotto $p_{\text{train}}$, il minimo della loss pesata
converge a quello giusto al crescere di $m$.

Con $m$ finito, però, stimare il rapporto di densità in alta dimensione è
difficile, e la varianza di $\mathcal{L}_w$ cresce con $\mathbb{E}[w^2]$:
quando pochi esempi ricevono pesi enormi, la varianza esplode. Il rimedio
proposto da Shimodaira è appiattire i pesi, usando
$w^\lambda$ con $\lambda
\in [0,1]$: con $\lambda = 0$ si ignora lo shift, con $\lambda = 1$ lo si
corregge del tutto, e con i valori intermedi si sceglie un compromesso fra
distorsione e varianza {cite}`shimodaira2000improving`. La **dimensione
effettiva del campione** (*effective sample size*) dice a quanti esempi non
pesati equivale il campione pesato,
$m_{\text{eff}} = \bigl(\sum_i w_i\bigr)^2 / \sum_i w_i^2$, e si riduce
drasticamente non appena pochi pesi dominano gli altri.

Non occorre, d'altra parte, stimare le due densità una per una. Un
classificatore addestrato a distinguere gli esempi di addestramento da quelli
di produzione, su $m_{\text{tr}}$ e $m_{\text{prod}}$ esempi rispettivamente,
fornisce direttamente il rapporto,
$w(\mathbf{x}) =
\frac{m_{\text{tr}}}{m_{\text{prod}}}\,\frac{P(\text{prod}\mid\mathbf{x})}{1 -
P(\text{prod}\mid\mathbf{x})}$. È lo stesso classificatore che serve ad
accorgersi della deriva.

[La ripesatura serve soprattutto quando il modello è mal
specificato]{.pt-matita}: se la famiglia di modelli contiene la vera $P(y \mid
\mathbf{x})$, il minimo non pesato è già consistente, e i pesi aggiungono
soltanto varianza {cite}`shimodaira2000improving`.

Per il *label shift* il calcolo è più semplice, perché il rapporto dipende
soltanto dalla classe. Se $P(\mathbf{x} \mid y)$ resta invariata, vale
$p_{\text{prod}}(y \mid
\mathbf{x}) \propto p_{\text{train}}(y \mid
\mathbf{x})\;\pi_{\text{prod}}(y)/\pi_{\text{train}}(y)$, dove $\pi(y)$ è la
prevalenza della classe. Ne segue che un classificatore calibrato si può
correggere senza riaddestrarlo: basta moltiplicare le probabilità a posteriori
per $\pi_{\text{prod}}(y)/\pi_{\text{train}}(y)$ e rinormalizzare. Per la
malattia passata da uno su mille a uno su cinquanta, il fattore vale $20$ sui
positivi e $0{,}98/0{,}999
\approx 0{,}98$ sui negativi. Resta da stimare $\pi_{\text{prod}}$, che senza
etichette nuove si ricava con un algoritmo EM applicato alle probabilità a
posteriori {cite}`saerens2002adjusting` oppure invertendo la matrice di
confusione del modello {cite}`lipton2018detecting`.

Una difesa complementare è l’**out-of-distribution detection**, che riconosce
gli input troppo lontani dalla distribuzione di addestramento e, invece di
produrre una predizione con una sicurezza ingiustificata, si astiene o segnala
il caso. Il problema è particolarmente delicato per le reti profonde, che su
input fuori distribuzione tendono a essere *sicure e sbagliate* allo stesso
tempo. Due strumenti già incontrati vanno in questa direzione, la densità di
una mistura gaussiana ({doc}`Riduzione e clustering <riduzione-clustering>`)
e la One-Class SVM ({doc}`Il kernel trick <svm-kernel>`): entrambi segnalano
gli input che cadono dove la distribuzione di addestramento ha densità bassa.

`````

Un cambiamento della distribuzione nel tempo si chiama **deriva** (*drift*).
Per accorgersi di una deriva negli input basta un **classificatore di dominio**
(*classifier two-sample test*) {cite}`lopezpaz2017revisiting`.

In pratica si uniscono i dati di addestramento e quelli raccolti in
produzione, si scarta l'etichetta originale $y$ e si assegna a ogni esempio
un'etichetta nuova, 0 se l'esempio viene dall'addestramento e 1 se viene dalla
produzione. Poi si addestra un modello a indovinare la nuova etichetta dalle
sole caratteristiche $\mathbf{x}$. Questo modello, una specie di *detective*,
ci riesce solo se le due distribuzioni degli input sono diverse, e il suo
punteggio misura quanto lo sono.

Come punteggio si usa l'AUC, introdotta nella {doc}`sezione sulle metriche
<metriche>`: un valore di $0{,}5$ vuol dire che il detective non distingue le
due popolazioni e risponde a caso, mentre un valore di $1$ vuol dire che le
separa senza errori.

Un'AUC vicina a $0{,}5$, però, non vuol dire che vada tutto bene, e le ragioni
sono tre. La prima è che il detective vede soltanto gli input e non le
risposte: per costruzione, quindi, non può accorgersi di un cambiamento della
regola, in cui gli input restano gli stessi e cambia la risposta giusta. Ed è
proprio il caso più insidioso dei tre.

La seconda è che gli esempi nuovi possono essere ancora troppo pochi, e in quel
caso una differenza piccola ma reale resta nascosta nel rumore di
campionamento dell'AUC. La terza è che un classificatore di capacità limitata
può non accorgersi di un'interazione fra molte caratteristiche. In conclusione,
un'AUC alta è un allarme attendibile, mentre un'AUC vicina a $0{,}5$ non
dimostra che la deriva sia assente.

```python
import numpy as np
from sklearn.datasets import make_classification
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.model_selection import cross_val_score, train_test_split

X, y = make_classification(n_samples=400, n_features=8, n_informative=5,
                           n_redundant=1, random_state=0)
X_vecchi, X_nuovi, _, _ = train_test_split(X, y, test_size=0.25, random_state=0)

# in produzione arrivano gli stessi input, ma con la prima caratteristica
# scivolata di 1,5: è la deriva che il detective deve scoprire
X_derivati = X_nuovi.copy()
X_derivati[:, 0] += 1.5

def sospetto(X_prima, X_dopo):
    """Quanto bene un modello indovina da quale epoca viene un esempio."""
    X_tutti = np.vstack([X_prima, X_dopo])
    origine = np.hstack([np.zeros(len(X_prima)), np.ones(len(X_dopo))])
    return cross_val_score(GradientBoostingClassifier(random_state=0),
                           X_tutti, origine, cv=5, scoring="roc_auc").mean()

print(f"produzione con la deriva : {sospetto(X_vecchi, X_derivati):.3f}")
print(f"produzione senza deriva  : {sospetto(X_vecchi, X_nuovi):.3f}")
```

```text
produzione con la deriva : 0.736
produzione senza deriva  : 0.511
```

I due numeri sono le due letture possibili dello strumento. Il secondo,
$0{,}511$, corrisponde al caso in cui non è cambiato niente: il detective
risponde a caso, come chi lanciasse una monetina. Il primo, $0{,}736$, è
l'allarme: basta che una sola caratteristica si sposti di un'unità e mezza
perché l'epoca di provenienza di un esempio diventi in buona parte
riconoscibile.

## Imparare un esempio alla volta

Il riaddestramento a intervalli aggiorna il modello a scatti, e fra un
riaddestramento e il successivo lo lascia fermo. L'alternativa è aggiornarlo
dopo ogni esempio, appena se ne conosce la risposta giusta, conservando
soltanto i parametri e non gli esempi già visti. Questo modo di procedere si
chiama **apprendimento online** (*online learning*).

Con l'apprendimento online cambia anche la domanda di partenza. Non ci si
chiede più quanto il modello sbaglierà su esempi estratti dalla stessa
distribuzione dell'addestramento, perché qui non si suppone che gli esempi
provengano da una distribuzione fissa. Il successo si misura invece con il
**rimpianto** (*regret*), cioè con quanto si è perso rispetto alla migliore
scelta fissa, fatta col senno di poi conoscendo tutti gli esempi arrivati.

`````{tab} Elementare

Il filtro antispam impara un'email alla volta. Arriva un messaggio, il filtro
dà il suo verdetto, e poco dopo tu gli dici se aveva ragione, lasciando l'email
dov'è oppure ripescandola dal cestino. A quel punto il filtro corregge un poco
le sue regole, nella direzione che su quell'email avrebbe ridotto l'errore, e
passa all'email successiva. È la discesa del gradiente, applicata un esempio
alla volta.

Il filtro non conserva le email vecchie, perché gli bastano le regole che ha
adesso. Tiene inoltre le regole dentro un recinto: i pesi che danno alle
parole, considerati tutti insieme, non possono superare una certa misura, e
così una parola che compare in mille messaggi di spam non finisce per pesare
all'infinito.

Tutto dipende da quanto il filtro corregge ogni volta. Con correzioni grandi il
filtro insegue ogni singola email; con correzioni piccole impara lentamente. La
misura che funziona meglio sta nel mezzo e cambia col tempo: la correzione si
accorcia man mano che le email si accumulano, come uno diviso la radice
quadrata del numero di email arrivate, e alla centesima email vale un decimo
della prima.

A fine anno, con tutte le email davanti, cerchi il miglior filtro fisso:
quello che, applicato fin dal primo giorno, avrebbe sbagliato meno di tutti. Il
rimpianto misura quanto il filtro che ha imparato strada facendo ha sbagliato
in più rispetto a quel filtro fisso.

Un teorema garantisce che [il rimpianto cresce al più come la radice del numero
di email, cioè più lentamente delle email stesse]{.pt-matita}. Se ad esempio
dopo cento email il rimpianto fosse dieci, dopo diecimila sarebbe al più cento,
e il rimpianto per email scenderebbe da un decimo a un centesimo. Al crescere
delle email, quindi, il rimpianto per email tende a zero.

In generale non si può promettere una crescita più lenta della radice. Se le
email fossero decise a testa o croce, infatti, nessun filtro potrebbe
indovinarle; eppure a fine anno uno dei filtri fissi sembrerebbe migliore degli
altri, per pura fortuna, di una quantità che cresce come la radice. Lanciando
cento monete, ad esempio, ci si aspettano cinquanta teste, e cinquantacinque
sono un risultato normale; con diecimila monete ci si aspettano cinquemila
teste, più o meno cinquanta.

Si può fare meglio solo se il problema ha una struttura favorevole. Se ogni
email punisce con decisione qualunque filtro lontano dal migliore, con un
errore che sale come le pareti di una conca ripida e non come un fondovalle
piatto, la correzione si può accorciare più in fretta, come uno diviso il
numero di email. In quel caso il rimpianto cresce soltanto come il logaritmo,
cioè pochissimo.

La garanzia della radice non fa alcuna ipotesi sulle email: vale anche se chi
le scrive cerca apposta di ingannare il filtro, perché il confronto è sempre
con il miglior filtro fisso su quelle stesse email.

Se poi le email vengono tutte dalla stessa urna, si ottiene un vantaggio in
più. Fai la media dei filtri usati giorno per giorno, regola per regola (per
ogni parola, il peso medio che ha avuto durante l'anno): il filtro che ne
risulta va bene sulle email nuove quasi quanto il miglior filtro fisso, che con
un'urna fissa è il migliore in assoluto. E per ottenerlo non hai mai dovuto
conservare tutte le email.

Si prende la media dei filtri, e non l'ultimo, perché il rimpianto è una somma
su tutti i giorni: la garanzia riguarda la somma, e quindi si trasferisce alla
media.

Il punto di rottura sta nel termine di confronto. Il rimpianto si misura
rispetto al miglior filtro *fisso*, ma se a metà anno gli spammer cambiano
trucco, nessun filtro fisso va bene per tutto l'anno: in quel caso un
rimpianto piccolo promette poco.

Le correzioni che si accorciano, poi, rendono il filtro sempre più lento a
reagire. Dopo diecimila email ogni correzione vale un
centesimo della prima, e il filtro si adatta molto lentamente al trucco nuovo.
Con correzioni di misura fissa, invece, il filtro resta pronto a seguire i
cambiamenti, ma oscilla anche quando non cambia niente, perché ogni email lo
sposta della stessa misura, che il filtro avesse già ragione o no. La misura
giusta dipende da quanto spesso gli spammer cambiano trucco, e questo non si sa
in anticipo.

C'è anche chi cambia il termine di confronto: invece che con il miglior filtro
fisso, confronta il filtro con il miglior filtro a cui è permesso cambiare
qualche volta durante l'anno, e rispetto a questo il rimpianto torna a
promettere qualcosa.

`````

`````{tab} Superiore

Il quadro di riferimento è l’**online convex optimization**. A ogni turno
$t = 1, \dots, T$ l'algoritmo sceglie $\mathbf{w}_t$ in un insieme convesso
$\mathcal{K}$ di diametro $D$; poi viene rivelata una perdita convessa
$\ell_t$, e l'algoritmo subisce la perdita $\ell_t(\mathbf{w}_t)$. Sulle
$\ell_t$ non si fa alcuna ipotesi statistica, e a sceglierle può essere un
avversario che conosce l'algoritmo. Il rimpianto misura la perdita in più
rispetto al miglior punto fisso scelto col senno di poi,

$$
R_T = \sum_{t=1}^{T} \ell_t(\mathbf{w}_t)
- \min_{\mathbf{w}\in\mathcal{K}} \sum_{t=1}^{T} \ell_t(\mathbf{w}),
$$

e un algoritmo si dice *senza rimpianto* (*no-regret*) se $R_T = o(T)$, cioè
se il rimpianto medio $R_T/T$ tende a zero. L'idea di confrontarsi con la
migliore strategia fissa col senno di poi viene dalla teoria dei giochi
ripetuti {cite}`hannan1957approximation`.

La **discesa del gradiente online** {cite}`zinkevich2003online` compie un passo
di gradiente sulla perdita appena subita e proietta il risultato su
$\mathcal{K}$,

$$
\mathbf{w}_{t+1} = \Pi_{\mathcal{K}}\big(\mathbf{w}_t - \eta_t\,\nabla \ell_t(\mathbf{w}_t)\big),
$$

e, se $\|\nabla \ell_t\| \le G$ e $\eta_t = D/(G\sqrt{t})$, garantisce $R_T \le
\tfrac{3}{2}\,GD\sqrt{T}$ {cite}`hazan2016introduction`. [Senza altre ipotesi
l'ordine $\sqrt{T}$ non si può migliorare]{.pt-matita}: con perdite lineari
scelte a caso, infatti, ogni algoritmo subisce un rimpianto atteso
$\Omega(GD\sqrt{T})$. Con perdite dotate di più struttura, invece, l'ordine
migliora: se le $\ell_t$ sono $\alpha$-fortemente convesse, il passo
$\eta_t = 1/(\alpha t)$ porta il rimpianto a $O\big((G^2/\alpha)\log T\big)$
{cite}`hazan2007logarithmic`.

Quando i dati sono i.i.d., invece, il rimpianto si traduce in una garanzia
statistica. Se la perdita è convessa nel primo argomento e assume valori in
$[0,1]$, il punto medio $\bar{\mathbf{w}} = \frac{1}{T}\sum_t \mathbf{w}_t$ ha,
con probabilità almeno $1-\delta$, un rischio che non supera la perdita media
subita online più $\sqrt{2\ln(1/\delta)/T}$
{cite}`cesabianchi2004generalization`. Qui il rischio
$L(\mathbf{w}) = \mathbb{E}[\ell(\mathbf{w};\mathbf{x},y)]$ è la perdita
attesa su un esempio nuovo.

La perdita media online supera di $R_T/T$ quella del miglior punto fisso sul
campione; questa, a sua volta, non supera la perdita empirica del
minimizzatore del rischio, che per la disuguaglianza di Hoeffding dista al più
$\sqrt{\ln(1/\delta)/(2T)}$ dal suo rischio. Combinando queste disuguaglianze
si ottiene che, con probabilità almeno $1-2\delta$, il rischio di
$\bar{\mathbf{w}}$ resta entro $\min_{\mathbf{w}\in\mathcal{K}} L(\mathbf{w}) +
R_T/T + O\big(\sqrt{\ln(1/\delta)/T}\big)$. È la conversione *online-to-batch*,
in cui il rimpianto medio svolge il ruolo dell'errore di stima.

Il punto di rottura è il confronto con un punto fisso. Se il bersaglio si
muove, la misura appropriata è il **rimpianto dinamico** (*dynamic regret*),
calcolato rispetto a una successione $\mathbf{u}_1, \dots, \mathbf{u}_T$ con
lunghezza di cammino $P_T = \sum_t \|\mathbf{u}_{t+1} - \mathbf{u}_t\|$. Con
passo fisso $\eta$ la discesa del gradiente online mantiene il rimpianto
dinamico al di sotto di
$\frac{7D^2}{4\eta} + \frac{D\,P_T}{\eta} + \frac{\eta\,G^2 T}{2}$
{cite}`zinkevich2003online`.

Il terzo termine è il costo del passo fisso, che resta anche quando niente si
muove; il secondo penalizza un passo piccolo quando il bersaglio si sposta. Il
passo che bilancia il terzo termine con i primi due,
$\eta \propto \sqrt{(D^2 + D\,P_T)/(G^2 T)}$, dipende da $P_T$, che non si
conosce in anticipo. Nel problema della predizione con esperti, Herbster e
Warmuth hanno affrontato la stessa difficoltà confrontando l'algoritmo con il
miglior esperto autorizzato a cambiare un numero fissato di volte
{cite}`herbster1998tracking`.

`````

Il rimpianto ricompare in due capitoli successivi. Nell’{doc}`apprendimento per
imitazione </DeepReinforcementLearning/imitazione>` è la proprietà che
l'algoritmo DAgger richiede alla successione dei modelli che addestra; in
{doc}`Capire è accorciare </AutoSupervisione/capire-e-accorciare>`, nel
capitolo sull'auto-supervisione, si misura in bit, come lunghezza di un file
compresso rispetto a quella ottenuta dal miglior compressore possibile.

Il primo esperimento misura il rimpianto su flussi di esempi sempre più lunghi.
Il modello è una regressione logistica che si corregge dopo ogni esempio con
passo $1/\sqrt{t}$ e che, se i pesi escono da una palla di raggio $5$, li
riporta dentro, perché la garanzia richiede un insieme limitato. La palla di
raggio $5$ è l'insieme convesso
$\mathcal{K} = \{\mathbf{w} : \lVert\mathbf{w}\rVert \le
5\}$, cioè i pesi la cui lunghezza non supera $5$.

Il passo è della forma $c/\sqrt{t}$ con $c = 1$, invece del $c = D/G$ del
teorema di Zinkevich, dove $D$ è il diametro dell'insieme ammesso per i pesi e
$G$ il massimo della norma del gradiente. Con un $c$ qualunque il rimpianto
resta di ordine $\sqrt{T}$, e cambia soltanto la costante che lo moltiplica.

La perdita è la cross-entropy (o *log-loss*), la misura con cui la
regressione logistica valuta quanto ha sbagliato. Il miglior modello fisso col
senno di poi si trova risolvendo la regressione sull'intero flusso; il suo
minimo cade dentro la palla, e quindi è anche il migliore in $\mathcal{K}$. Il
rimpianto è la differenza fra le due perdite totali, quella dell'apprendimento
online e quella del modello fisso.

```python
import numpy as np

rng = np.random.default_rng(0)
w_vero = np.array([2.0, -1.5, 1.0, 0.5, -0.5])   # la regola che genera le risposte
RAGGIO = 5.0                                      # K: i pesi di norma al più 5

def perdita(w, X, y):
    """La cross-entropy della regressione logistica, esempio per esempio (y vale 0 o 1)."""
    z = X @ w
    return np.logaddexp(0, z) - y * z

def online(X, y):
    """Discesa del gradiente online, passo 1/radice(t): risponde, paga, corregge."""
    w = np.zeros(X.shape[1])
    pagato = 0.0
    for t in range(len(y)):
        z = X[t] @ w
        pagato += np.logaddexp(0, z) - y[t] * z       # prima risponde, poi scopre y
        w -= (1 / np.sqrt(t + 1)) * (1 / (1 + np.exp(-z)) - y[t]) * X[t]
        if np.linalg.norm(w) > RAGGIO:                # la proiezione su K
            w *= RAGGIO / np.linalg.norm(w)
    return pagato

def col_senno_di_poi(X, y, passi=25):
    """La perdita del miglior w fisso sull'intero flusso (metodo di Newton)."""
    w = np.zeros(X.shape[1])
    for _ in range(passi):
        p = 1 / (1 + np.exp(-X @ w))
        w -= np.linalg.solve((X * (p * (1 - p))[:, None]).T @ X, X.T @ (p - y))
    return perdita(w, X, y).sum()

for T in (1_000, 10_000, 100_000):
    X = rng.uniform(-1, 1, size=(T, 5))
    y = (rng.random(T) < 1 / (1 + np.exp(-X @ w_vero))).astype(float)
    R = online(X, y) - col_senno_di_poi(X, y)
    print(f"T = {T:>6}: rimpianto {R:5.1f}   per esempio {R / T:.4f}"
          f"   diviso la radice di T {R / np.sqrt(T):.2f}")
```

```text
T =   1000: rimpianto  20.0   per esempio 0.0200   diviso la radice di T 0.63
T =  10000: rimpianto  27.6   per esempio 0.0028   diviso la radice di T 0.28
T = 100000: rimpianto  63.2   per esempio 0.0006   diviso la radice di T 0.20
```

Mentre gli esempi aumentano di cento volte, il rimpianto cresce da $20$ a
$63$, e diviso per il numero degli esempi scende da due centesimi a sei
decimillesimi. Si noti che scende anche il rimpianto diviso per $\sqrt{T}$.

Il $\sqrt{T}$ della garanzia descrive infatti il caso peggiore, quello di un
avversario, mentre su esempi estratti da una distribuzione fissa il rimpianto
può crescere più lentamente, come accade qui. Nessuna delle due garanzie sul
rimpianto, però, promette questa crescita più lenta per questo algoritmo:
quella logaritmica richiede perdite fortemente convesse ovunque, e la
cross-entropy non lo è. Tre flussi estratti una volta sola, poi, non bastano a
stabilire con quale legge il rimpianto cresca.

Il secondo esperimento mette alla prova il punto di rottura. Si usano venti
flussi di ventimila esempi ciascuno, in cui la regola cambia a metà, e quattro
modelli: uno addestrato sui primi duemila esempi e poi lasciato fermo, e tre
che imparano online con passi diversi. Per ciascun modello si misura la
perdita in più rispetto a chi conosce la regola vera, prima del cambio, subito
dopo il cambio e alla fine del flusso.

```python
import numpy as np

rng = np.random.default_rng(0)
FLUSSI, T, CAMBIO = 20, 20_000, 10_000
w_prima = np.array([2.0, -1.5, 1.0, 0.5, -0.5])
w_dopo = np.array([-1.0, -1.5, 2.0, 0.5, 1.5])    # a metà flusso la regola cambia
RAGGIO = 5.0                                       # K: i pesi di norma al più 5

X = rng.uniform(-1, 1, size=(FLUSSI, T, 5))
Z = np.where(np.arange(T) < CAMBIO, X @ w_prima, X @ w_dopo)   # i punteggi veri
y = (rng.random((FLUSSI, T)) < 1 / (1 + np.exp(-Z))).astype(float)
perdita = lambda z, y: np.logaddexp(0, z) - y * z
minima = perdita(Z, y)          # quello che paga chi conosce la regola, istante per istante

def online(passo):
    """Venti flussi insieme, uno per riga: la perdita pagata a ogni esempio."""
    w = np.zeros((FLUSSI, 5))
    pagata = np.empty((FLUSSI, T))
    for t in range(T):
        z = (X[:, t] * w).sum(axis=1)
        pagata[:, t] = perdita(z, y[:, t])            # prima risponde, poi scopre y
        w -= passo(t + 1) * (1 / (1 + np.exp(-z)) - y[:, t])[:, None] * X[:, t]
        norme = np.sqrt((w * w).sum(axis=1, keepdims=True))
        w *= np.minimum(1.0, RAGGIO / norme)          # la proiezione su K
    return pagata

def fermo():
    """Addestrato una volta sui primi 2000 esempi di ogni flusso, e mai più toccato."""
    pagata = np.empty((FLUSSI, T))
    for f in range(FLUSSI):
        A, b, w = X[f, :2000], y[f, :2000], np.zeros(5)
        for _ in range(25):                           # metodo di Newton
            p = 1 / (1 + np.exp(-A @ w))
            w -= np.linalg.solve((A * (p * (1 - p))[:, None]).T @ A, A.T @ (p - b))
        pagata[f] = perdita(X[f] @ w, y[f])
    return pagata

finestre = {"prima del cambio": slice(5_000, CAMBIO),
            "i 1000 dopo": slice(CAMBIO, CAMBIO + 1_000),
            "gli ultimi 2000": slice(T - 2_000, T)}
print(" " * 22 + "".join(f"{nome:>18}" for nome in finestre))
for nome, pagata in [("fermo", fermo()),
                     ("passo 1/radice(t)", online(lambda t: 1 / np.sqrt(t))),
                     ("passo fisso 0,05", online(lambda t: 0.05)),
                     ("passo fisso 0,2", online(lambda t: 0.2))]:
    in_piu = pagata - minima      # la perdita in più rispetto a chi conosce la regola
    print(f"{nome:22}" + "".join(f"{in_piu[:, s].mean():18.4f}" for s in finestre.values()))
```

```text
                        prima del cambio       i 1000 dopo   gli ultimi 2000
fermo                             0.0012            0.3884            0.3894
passo 1/radice(t)                 0.0008            0.2246            0.0010
passo fisso 0,05                  0.0033            0.0678            0.0031
passo fisso 0,2                   0.0138            0.0303            0.0133
```

Il modello fermo funziona bene finché il mondo resta quello dei suoi duemila
esempi, ma dopo il cambio subisce $0{,}39$ di perdita in più a ogni
esempio, per sempre. Fra i modelli online, invece, l'ordine si rovescia da una
colonna all'altra. Nei periodi tranquilli il passo che si accorcia è il più
preciso, con $0{,}0008$ contro i $0{,}0138$ del passo fisso più lungo; subito
dopo il cambio è il più lento a recuperare, con $0{,}2246$ contro $0{,}0303$,
più di sette volte tanto. Il passo fisso più corto sta in mezzo in tutte le
colonne: è un compromesso fra prontezza e precisione, e nessun passo fisso
riesce ad avere tutte e due.

La {numref}`fig-bersaglio-che-si-sposta` segue due dei modelli su un solo
flusso e, invece della perdita, mostra quanto i loro pesi distano da quelli
della regola vera.

```{figure} ../figures/bersaglio-che-si-sposta.svg
:name: fig-bersaglio-che-si-sposta
:alt: "Animazione: due curve avanzano da sinistra a destra, la distanza fra i pesi di due modelli e quelli della regola vera, esempio dopo esempio. La curva teal, col passo che si accorcia, scende presto e resta bassa e liscia; la curva terracotta, col passo fisso, scende altrettanto presto ma resta più alta e tremolante. A metà, dove una linea verticale segna il cambio della regola, tutte e due saltano in alto, perché la regola vera si è spostata: la terracotta torna giù in poche centinaia di esempi, la teal ridiscende lentamente per migliaia. Alla fine la teal è di nuovo la più bassa."
:width: 92%

La distanza fra i pesi di due modelli online e quelli della regola vera, su un
flusso come quelli dell'esperimento. Col passo che si accorcia la distanza
scende e resta bassa, ma quando a metà la regola cambia ci mette migliaia di
esempi a riavvicinarsi; col passo fisso da $0{,}2$ si riavvicina in poche
centinaia, e in cambio non smette mai di oscillare.
```

## Quando è il modello a cambiare i dati

Resta un ultimo caso, il più sottile, in cui i dati cambiano *a causa* del
modello. Gli autori della "parabola" ne avevano già notato una forma vicina in
Google Flu Trends, dove a spostare i dati non era il modello che stimava
l'influenza, ma l'algoritmo del motore di ricerca: aggiornandolo con i termini
suggeriti e le diagnosi proposte per i sintomi, era Google stessa a cambiare i
dati che il suo modello leggeva {cite}`lazer2014parable`.

Nei sistemi moderni questo **circuito di retroazione** (*feedback loop*) è
frequente. Un sistema di raccomandazione, ad esempio, mostra i contenuti che
secondo le sue previsioni piaceranno; l'utente sceglie fra *quelli*, e i clic
raccolti confermano al modello che aveva ragione, qualunque cosa avesse
mostrato. Allo stesso modo, un modello di credito nega il prestito a chi
giudica rischioso: di quelle persone non si saprà mai se avrebbero restituito
i soldi, e i dati futuri conterranno solo le storie di chi il prestito l'ha
ottenuto.

In entrambi i casi il modello, invece del mondo, osserva le conseguenze delle
proprie decisioni. Misurato sui propri numeri può perfino sembrare sempre più
bravo, mentre restringe il mondo che vede alle sue decisioni passate: chi
guarda un video di cucina ne riceve altri dieci, e non scoprirà mai la musica.

In questo caso il riaddestramento periodico non basta, perché ogni
riaddestramento usa dati che il modello precedente ha contribuito a produrre.
Il modello rincorre i dati, e i dati si spostano a causa del modello: resta
allora da chiedersi se questa rincorsa abbia una fine.

`````{tab} Elementare

Un sistema che consiglia video viene riaddestrato ogni settimana sui clic della
settimana prima. Quei clic, però, dipendono dal sistema stesso, perché gli
utenti hanno scelto fra i video che il sistema aveva deciso di mostrare. Così
ogni riaddestramento insegue un bersaglio che il modello precedente ha
spostato.

A questo punto possono succedere due cose. Nella prima i consigli spostano di
poco i gusti: l'utente guarda qualche video di cucina in più, ma resta quello
che era. Se lo spostamento è minore di quanto servirebbe a cambiare ciò che il
modello impara dai clic, le rincorse si accorciano settimana dopo settimana.
Alla fine il modello si ferma in un punto di equilibrio, in cui, riaddestrato
sui clic che lui stesso produce, non cambia più.

Se invece i consigli spostano molto i gusti, ogni settimana il modello trova un
pubblico diverso da quello su cui si è preparato, e i riaddestramenti possono
inseguirsi senza fermarsi mai.

[Anche quando la rincorsa si ferma, l'equilibrio raggiunto può non essere il
migliore possibile]{.pt-matita}, perché il modello e i gusti che ha contribuito
a creare si confermano a vicenda. Il video di cucina che non porterà mai alla
musica è un equilibrio di questo tipo.

`````

`````{tab} Superiore

Il quadro formale è la *performative prediction*
{cite}`perdomo2020performative`. Il modello di parametri $\theta$ induce la
distribuzione dei dati futuri, $\mathcal{D}(\theta)$, e il rischio che conta è
quello performativo, $\mathrm{PR}(\theta) = \mathbb{E}_{z \sim
\mathcal{D}(\theta)}\,\ell(z;\theta)$, dove $z = (\mathbf{x}, y)$ è un esempio.
Il riaddestramento a intervalli corrisponde all'iterazione

$$
\theta_{t+1} = \arg\min_\theta\,
\mathbb{E}_{z\sim\mathcal{D}(\theta_t)}\,\ell(z;\theta).
$$

Se la perdita è $\gamma$-fortemente convessa in $\theta$ e $\beta$-liscia (in
$\theta$ e nei dati congiuntamente), e se il modello sposta poco i dati,
l'iterazione converge linearmente a un unico punto **performativamente
stabile**, cioè a un $\theta$ che resta ottimo sui dati che esso stesso
produce. La condizione che precisa quanto poco il modello sposti i dati è
$W_1\big(\mathcal{D}(\theta), \mathcal{D}(\theta')\big) \le
\varepsilon\,\lVert\theta - \theta'\rVert$, dove $W_1$ è la distanza di
Wasserstein-1 fra distribuzioni e $\varepsilon < \gamma/\beta$.

Sono ipotesi restrittive, e se una di esse non vale il riaddestramento può non
convergere affatto. [Un punto stabile non è necessariamente ottimo]{.pt-matita}:
in generale il punto fisso del riaddestramento non minimizza $\mathrm{PR}$.

`````

Il {doc}`capitolo sui sistemi di raccomandazione
</SistemiRaccomandazione/overview>` riprende il circuito di retroazione e lo
tratta come la struttura stessa del problema, non come un effetto collaterale.

`````{tab} Elementare

```{admonition} Da ricordare
:class: important
- L'apprendimento supervisionato si basa su un'ipotesi che di solito non viene
  dichiarata: che i dati di ieri e quelli di domani vengano dalla stessa urna.
  Nessuna legge garantisce che il mondo la rispetti.
- L'urna può cambiare in tre modi, che vanno distinti perché richiedono rimedi
  diversi. Possono cambiare le domande (l'app che riconosce le piante,
  addestrata d'estate e usata d'inverno: le foto sono diverse, ma un abete
  resta un abete); possono cambiare le proporzioni delle risposte (la malattia
  rara che diventa un'epidemia: i sintomi sono gli stessi, ma i malati sono più
  frequenti); oppure può cambiare la regola (le parole che nel 2005 segnalavano
  una truffa e oggi arrivano da un negozio serio). L'ultimo è il caso peggiore,
  perché nessuna quantità di dati vecchi può insegnare una regola nuova.
- La validazione classica non protegge da questi cambiamenti, perché
  addestramento, validazione e test sono tre ritagli della stessa vecchia
  fotografia: è come guidare guardando lo specchietto retrovisore. Se i dati
  hanno una data, la prova onesta è addestrare sul passato e verificare sul
  futuro.
- I rimedi più usati sono abitudini prima che formule: sorvegliare il modello
  mentre lavora (gli input somigliano a quelli di ieri? le risposte sono
  cambiate di colpo?), riaddestrarlo periodicamente su dati recenti, valutarlo
  su dati raccolti dopo l'addestramento e lasciargli la possibilità di dire
  «non lo so».
- Un modello può anche imparare mentre lavora, un esempio alla volta. Lo si
  giudica con il rimpianto, che misura quanto sbaglia in più del miglior modello
  fisso scelto col senno di poi, e la garanzia vale qualunque cosa facciano i
  dati. Se però il mondo cambia a metà strada, un rimpianto piccolo promette
  poco, le correzioni che si accorciano rendono il modello lento davanti al
  cambiamento e quelle di misura fissa lo fanno oscillare sempre.
- Bisogna fare attenzione ai casi in cui è il modello stesso a produrre i dati
  di domani: se mostra solo certi contenuti, vedrà solo clic su quelli; se nega
  il prestito, non saprà mai chi lo avrebbe restituito. Da quel momento il
  modello osserva le conseguenze delle proprie decisioni invece del mondo, e
  riaddestrarlo spesso può non bastare. La rincorsa si ferma, a certe
  condizioni, quando il modello sposta di poco i dati, e anche allora
  l'equilibrio non è necessariamente il migliore.
- Google Flu Trends è la parabola da ricordare. Un modello che va bene sul
  passato può sbagliare per due ragioni, perché ha imparato l'inverno invece
  dell'influenza e perché il mondo che osserva cambia, e le verifiche fatte sul
  passato non se ne accorgono.
```

`````

`````{tab} Superiore

```{admonition} Da ricordare
:class: important
- L'apprendimento supervisionato si basa su un'ipotesi implicita: i dati di
  addestramento e quelli che il modello incontra in produzione vengono dalla
  stessa distribuzione (i.i.d.).
- Le tre famiglie di dataset shift si distinguono in base a quale
  distribuzione condizionata resta ferma: *covariate shift* (cambia
  $P(\mathbf{x})$, resta $P(y \mid \mathbf{x})$), *label shift* (cambia
  $P(y)$, resta $P(\mathbf{x} \mid y)$) e *concept shift* (cambia
  $P(y \mid \mathbf{x})$ a $P(\mathbf{x})$ ferma, cioè cambia la regola
  stessa). Questa classificazione non esaurisce i casi, e in letteratura
  *concept drift* indica spesso qualunque cambiamento nel tempo.
- La validazione classica non protegge, perché il validation set e il test set
  sono ritagli dello stesso passato e, senza un'ipotesi sulla distanza fra le
  distribuzioni, non vincolano l'errore in produzione. Con dati temporali è
  preferibile lo split temporale a origine mobile.
- I rimedi onesti sono il monitoraggio in produzione, il retraining periodico
  e la validazione su dati raccolti dopo l'addestramento. L’*importance
  weighting* corregge il covariate shift con un cambio di misura, ma solo se il
  supporto di produzione è contenuto in quello di addestramento e il rapporto
  di densità si sa stimare; per tenere bassa la varianza si usano pesi
  appiattiti.
- Nell'apprendimento online, su perdite convesse, la discesa del gradiente
  online ha rimpianto $O(GD\sqrt{T})$ senza alcuna ipotesi statistica sui dati,
  e con dati i.i.d. la media degli iterati eredita la garanzia
  (*online-to-batch*). Contro un bersaglio che si muove il passo decrescente
  reagisce lentamente, mentre il passo fisso subisce un costo $\eta G^2 T/2$
  anche quando il bersaglio è fermo: il passo giusto dipende quindi da quanto
  si muove il mondo.
- Nei feedback loop le decisioni del modello generano i dati futuri
  (raccomandazioni, credito), e il modello smette di osservare il mondo e
  comincia a osservare sé stesso. Nel quadro della *performative prediction* il
  riaddestramento ripetuto converge a un punto stabile se la perdita è
  fortemente convessa e liscia e se $\varepsilon < \gamma/\beta$; un punto
  stabile, però, non è necessariamente ottimo.
- Google Flu Trends resta la parabola di riferimento: il suo adattamento
  iniziale ai dati era già in parte spurio, e un modello che va bene sul
  passato può invecchiare senza dare segnali {cite}`lazer2014parable`.
```

`````

Un modello non segnala quando lo si interroga lontano dai suoi esempi, ed è
proprio ciò che accade con il covariate shift. I {doc}`processi gaussiani
<processi-gaussiani>`, invece, accompagnano ogni previsione con la propria
incertezza, ampia dove gli esempi mancano e ridotta dove abbondano. Nemmeno
loro, però, segnalano un cambiamento della regola, perché la loro incertezza
dipende da dove si trovano gli esempi, non da che cosa dicono.
