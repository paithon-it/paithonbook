---
titolo_ricerca: "Distillazione: il modello piccolo che imita"
descrizione: "Che cos'è la distillazione: un modello piccolo impara dalle
  risposte di uno grande, e un esperimento mostra che cosa c'è dentro un
  «quasi»."
---
# Un modello piccolo che imita: la distillazione

Un maestro guarda una cifra scritta a mano da un bambino e dice: «È un 7». Un
altro maestro guarda la stessa cifra e dice: «È un 7, ma per un soffio: è
scritta in modo tale che la si potrebbe scambiare per un 1, mentre non la si
potrebbe mai prendere per un 8».

Il secondo maestro ha detto la stessa cosa del primo, e qualcosa in più. Quel
di più non riguarda soltanto la cifra che ha davanti, ma il modo in cui sono
fatte tutte le cifre: leggendo cifre per anni, il maestro ha imparato che il 7
somiglia all’1 e non somiglia all’8. La sola etichetta «7» non trasmette niente
di tutto questo.

La distillazione è il procedimento con cui un modello grande trasmette quel
sapere a un modello piccolo. Resta da capire che cosa riceva il modello
piccolo, oltre all’etichetta.

## Che cosa c’è dentro un «quasi»

La quantizzazione e la potatura riducono un modello già addestrato. La
distillazione procede in un altro modo: costruisce un modello nuovo, piccolo fin
dall’inizio, detto **studente** (*student*), e lo addestra non soltanto sulle
risposte giuste, ma anche su quelle che darebbe il modello grande, detto
**maestro** (*teacher*), compresi i suoi dubbi.

`````{tab} Elementare

Un maestro che legge cifre da trent’anni, se glielo si chiede, sa dire quanto
scommetterebbe su ciascuna delle dieci cifre: quasi tutto sul sette, un poco
sull’uno, niente sull’otto. Se non glielo si chiede, però, risponde soltanto
«sette», con una sicurezza di 0,9999, e i suoi dubbi restano un borbottio che
nessuno sente.

Per farlo parlare gli si mette davanti una manopola: più la si alza, più il
maestro si dilunga sui suoi dubbi. Con la manopola su uno parla come sempre. Su
quattro, quel «0,9999» diventa «0,9 sul sette, 0,09 sull’uno, 0,001 sull’otto»:
il sette resta la cifra più probabile, ma ora si vedono anche i suoi dubbi,
cioè quanto scommette sulle altre cifre, come in una fotografia troppo
contrastata compaiono i dettagli nelle ombre quando le si schiarisce. Girata
fino in fondo, invece, la manopola rovina tutto: ogni cifra sembra plausibile
al maestro, e non si capisce più quale avesse scelto. Questa manopola si chiama
**temperatura**.

Dall’altra parte del banco c’è il modello piccolo, lo studente, che deve
imparare a riconoscere le cifre. Lo studente ascolta due voci: il registro,
dove qualcuno ha scritto la risposta giusta, e i commenti del maestro. Alle due
voci dà un peso diverso, sette parti al maestro e tre al registro. Chi addestra
lo studente sceglie questa proporzione: meno ci si fida del maestro, più parti
si assegnano al registro.

La temperatura vale però per tutti e due: quando la si alza, si dilunga anche
lo studente. Le due risposte, allora, si somigliano di più, e la
correzione che lo studente riceve si indebolisce proprio mentre gli si mostrano
le sfumature. Per compensare, la correzione si moltiplica per il quadrato della
temperatura: con la manopola su quattro, per sedici.

Tuttavia il quadrato è il fattore giusto soltanto quando la temperatura è molto
alta. Con la manopola su quattro la correzione si indebolisce meno di sedici
volte, e dopo la moltiplicazione per sedici risulta più forte di quanto fosse
con la manopola su uno. Lo studente, quindi, dà al maestro più delle sette
parti su dieci previste. Il metodo funziona lo stesso, perché la proporzione si
ritocca osservando i risultati; chi crede di averla fissata a sette contro tre,
però, ha in mano un numero che non descrive ciò che accade in classe.

Una cifra accompagnata dalla sola etichetta insegna allo studente un fatto solo:
che quel disegno è un sette. Accompagnata dal commento del maestro, invece, ne
insegna dieci, cioè quanto quel disegno somiglia a ciascuna delle dieci cifre.

[Il guadagno maggiore, però, ha una ragione più banale: viene dalla pila di
fogli che in fondo all’aula nessuno ha mai etichettato]{.pt-matita}. Il maestro
li commenta uno per uno, e per lo studente quei commenti valgono quanto quelli
sui fogli con l’etichetta. Etichettare un foglio costa lavoro, mentre un foglio
senza etichetta non costa niente: per questo, nella pratica, la distillazione
sfrutta questi fogli più di quanto dicano le spiegazioni abituali.

I commenti hanno un limite: il maestro sa commentare bene soltanto ciò che ha
imparato, e un maestro che ha visto le stesse poche etichette dello studente
non ha niente da aggiungere.

Lo studente eredita anche gli errori del maestro. Se il maestro è convinto che
un certo quattro scritto male sia un nove, lo studente si convince allo stesso
modo: sente ripetere quella convinzione con tutte le sue sfumature, e al
maestro dà più retta che al registro, sette parti contro tre. Per questo un
maestro sbagliato fa peggio di nessun maestro.

`````

`````{tab} Superiore

Consideriamo un classificatore che produce un logit $z_i$ per ogni classe; la
softmax trasforma i logit in probabilità. La distillazione
{cite}`hinton2015distilling` introduce nella softmax una **temperatura** $T$:

$$
p_i(T) = \frac{\exp(z_i / T)}{\sum_j \exp(z_j / T)}.
$$

Per $T = 1$ si ottiene la softmax ordinaria. Per $T > 1$ la distribuzione si
appiattisce, e i rapporti fra le probabilità piccole diventano numericamente
significativi; per $T \to \infty$ la distribuzione tende all’uniforme. Le
probabilità che il maestro produce in questo modo prendono il nome di
**bersagli morbidi** (*soft targets*). Si noti che la temperatura alta serve
soltanto durante l’addestramento: in inferenza lo studente torna a $T = 1$.

Lo studente si addestra minimizzando una combinazione di due termini:

$$
\mathcal{L} = (1-\alpha)\,\mathcal{L}_{\text{dura}}(\mathbf{z}^s, y)
+ \alpha\,T^2 \,\mathrm{KL}\!\big(p^t(T)\,\|\,p^s(T)\big),
$$

dove $\mathcal{L}_{\text{dura}}$ è l’entropia incrociata rispetto all’etichetta
vera, calcolata a $T = 1$ e non alla temperatura della distillazione. Il
secondo termine è la divergenza di Kullback-Leibler fra la distribuzione
morbida del maestro e quella dello studente, calcolate entrambe alla stessa
temperatura. La divergenza KL differisce dall’entropia incrociata rispetto ai
bersagli del maestro per un solo addendo, l’entropia del maestro, che non
dipende dallo studente; di conseguenza le due perdite hanno lo stesso
gradiente.

Nel codice dell’esperimento si usano $\alpha = 0{,}7$ e $T = 4$.

Il fattore $T^2$ cambia il peso del termine morbido rispetto a quello duro, e
la sua derivazione è più fragile di come la si presenta di solito. Derivando la
divergenza rispetto ai logit dello studente si ottiene
$\partial \mathrm{KL}/\partial z^s_i = (p^s_i - p^t_i)/T$, che contiene un solo
fattore $1/T$. Il secondo fattore compare soltanto linearizzando
$p^s_i - p^t_i$, e la linearizzazione richiede una temperatura alta rispetto
ai logit. In questo regime, che è quello in cui il lavoro originale svolge la
derivazione, la moltiplicazione per $T^2$ mantiene il termine morbido sulla
scala del termine duro, e quindi si può cambiare $T$ senza riaggiustare
$\alpha$.

Se inoltre i logit hanno media nulla su ciascun esempio, nello stesso limite il
gradiente vale $(z^s_i - z^t_i)/(K T^2)$, dove $K$ è il numero delle classi, e
ha quindi la forma del gradiente dell’errore quadratico fra i logit dello
studente e quelli del maestro. Ne segue che la regressione sui logit, con cui
Ba e Caruana addestravano i loro modelli imitatori {cite}`ba2014deep`, è un
caso limite della distillazione.

Fuori da quel regime la compensazione è soltanto approssimativa, e le
condizioni in cui l’approssimazione vale sono più difficili da raggiungere di
quanto sembri.
Consideriamo il maestro addestrato dal codice sulle cifre, i cui logit hanno
uno scarto tipico intorno a undici, e lo studente appena creato; calcoliamo il
gradiente della divergenza rispetto ai logit dello studente, su tutti gli
esempi. In queste condizioni l’esponente locale $\kappa$ di
$\|\nabla\| \propto T^{-\kappa}$ vale $1{,}01$ fra $T=1$ e $T=2$ e $1{,}13$
fra $2$ e $4$, e supera $2$ soltanto fra $8$ e $16$, come misura il codice che
fa variare la temperatura. In particolare, a $T=4$, che è la temperatura con
cui si addestra lo studente, la moltiplicazione per $T^2$ sovracompensa di 3,6
volte. Il
risultato dell’esperimento è buono lo stesso, perché $\alpha$ assorbe la
differenza.

Da dove venga il guadagno dello studente è meno ovvio di quanto si racconti di
solito. L’argomento tradizionale sostiene che i bersagli morbidi trasportino
informazione sulla struttura delle classi, la cosiddetta **conoscenza oscura**
(*dark knowledge*), cioè quali classi il maestro confonde e quali no. Questa
informazione agirebbe come un regolarizzatore, e ridurrebbe la varianza dello
studente.

Un secondo argomento si trova nella stessa pagina del lavoro originale, che lo
riprende da Buciluă, Caruana e Niculescu-Mizil {cite}`bucilua2006model`, ma si
cita molto meno: [i bersagli morbidi si possono calcolare su dati non
etichettati]{.pt-matita}. Questo sposta il problema: la domanda non è più
quanti esempi etichettati si abbiano, ma su quanti esempi il maestro possa
calcolare i bersagli morbidi.
L’esperimento sulle cifre separa i due contributi e li misura entrambi, e
mostra anche quanto dipendano da ciò che il maestro ha visto.

Il principio ammette varianti che questa perdita non descrive: si può far
imitare allo studente anche gli strati intermedi del maestro (FitNets
{cite}`romero2015fitnets`), addestrarlo sulle sequenze che il maestro genera
invece che sulle sole distribuzioni parola per parola {cite}`kim2016sequence`,
oppure distillare già durante il preaddestramento. Quest’ultima è la strada di
DistilBERT, che toglie a BERT il 40% dei parametri, ne conserva il 97% delle
capacità di comprensione del linguaggio ed è più veloce del 60%
{cite}`sanh2019distilbert`.

`````

## L’esperimento

Nell’esperimento il maestro è una rete larga, addestrata su tutte le etichette.
Lo studente è una rete minuscola, e vede pochissime etichette: quelle di
centoventi esempi su ottocentonovantotto, che sono metà della raccolta (l’altra
metà è tenuta da parte per misurare l’accuratezza). Vogliamo sapere che cosa
cambia se, oltre a quelle centoventi etichette, lo studente può leggere anche i
commenti del maestro, cioè le sue risposte a temperatura alta, su tutti gli
esempi, compresi quelli di cui non ha l’etichetta.

```python
import torch
from torch import nn
from torch.nn import functional as F
from sklearn.datasets import load_digits
from sklearn.model_selection import train_test_split

# un thread solo: due esecuzioni di fila danno lo stesso numero. Su un'altra
# macchina le ultime cifre ballano, perche' cambia l'ordine delle somme
torch.set_num_threads(1)

dati = load_digits()
X, Xte, y, yte = train_test_split(dati.data / 16.0, dati.target,
                                  test_size=0.5, random_state=0)
X = torch.tensor(X, dtype=torch.float32)
Xte = torch.tensor(Xte, dtype=torch.float32)
y, yte = torch.tensor(y), torch.tensor(yte)

POCHI = 120                      # le sole etichette che lo studente puo' vedere
Xpoche, ypoche = X[:POCHI], y[:POCHI]
TEMPERATURA = 4.0


def crea(taglie, seme):
    torch.manual_seed(seme)
    strati = []
    for dentro, fuori in zip(taglie, taglie[1:]):
        strati += [nn.Linear(dentro, fuori), nn.ReLU()]
    return nn.Sequential(*strati[:-1])       # l'ultima ReLU non serve


def accuratezza(modello):
    with torch.no_grad():
        return (modello(Xte).argmax(1) == yte).float().mean().item() * 100


def parametri(modello):
    return sum(p.numel() for p in modello.parameters())


def addestra_maestro(Xm, ym):
    """Il maestro: una rete larga, novecento passi sugli esempi che gli si
    danno."""
    maestro = crea([64, 512, 512, 10], seme=0)
    opt = torch.optim.Adam(maestro.parameters(), lr=1e-3)
    for _ in range(900):
        F.cross_entropy(maestro(Xm), ym).backward()
        opt.step()
        opt.zero_grad()
    return maestro


maestro = addestra_maestro(X, y)
print(f"maestro, con tutte le {len(X)} etichette: {accuratezza(maestro):.1f}%")


def morbida(uscita, bersaglio):
    """Quanto lo studente si discosta dai dubbi del maestro. Il fattore T*T
    rimette il termine morbido sulla scala di quello duro."""
    T = TEMPERATURA
    return F.kl_div(F.log_softmax(uscita / T, dim=1),
                    F.softmax(bersaglio / T, dim=1),
                    reduction="batchmean") * T * T


def studente(Xp, yp, Xm=None, logit=None, seme=1):
    """Uno studente minuscolo, addestrato sulle etichette (Xp, yp) e, se ci
    sono, sui commenti `logit` del maestro agli esempi Xm."""
    s = crea([64, 16, 10], seme)
    opt = torch.optim.Adam(s.parameters(), lr=3e-3)
    for _ in range(900):
        perdita = F.cross_entropy(s(Xp), yp)
        if logit is not None:
            perdita = 0.3 * perdita + 0.7 * morbida(s(Xm), logit)
        perdita.backward()
        opt.step()
        opt.zero_grad()
    return accuratezza(s)


def tre_condizioni(maestro, Xp, yp):
    """Tre studenti (semi 1, 2, 3) senza maestro, col maestro sui soli esempi
    etichettati, e col maestro su tutti gli esempi."""
    risultati = []
    for Xm in (None, Xp, X):
        logit = None
        if Xm is not None:
            with torch.no_grad():
                logit = maestro(Xm)
        risultati.append([studente(Xp, yp, Xm, logit, s) for s in (1, 2, 3)])
    return risultati


# tre condizioni, che servono a separare due cose che di solito si confondono:
# i dubbi del maestro, e il fatto che il maestro possa commentare esempi di cui
# lo studente non ha l'etichetta
nomi = ("niente maestro", "maestro sui soli 120", "maestro su tutti gli 898")
for etichetta, prove in zip(nomi, tre_condizioni(maestro, Xpoche, ypoche)):
    media = sum(prove) / len(prove)
    print(f"studente, {etichetta:<22} {media:.1f}%   "
          f"(tre semi: {', '.join(f'{p:.1f}' for p in prove)})")
piccolo = crea([64, 16, 10], seme=1)
print(f"lo studente ha {parametri(maestro) / parametri(piccolo):.0f} volte "
      f"meno parametri del maestro")
```

```text
maestro, con tutte le 898 etichette: 96.9%
studente, niente maestro         90.2%   (tre semi: 90.5, 90.2, 89.8)
studente, maestro sui soli 120   92.6%   (tre semi: 92.7, 92.0, 93.1)
studente, maestro su tutti gli 898 95.8%   (tre semi: 96.1, 95.4, 95.9)
lo studente ha 249 volte meno parametri del maestro
```

Fra lo studente senza maestro e quello con il maestro su tutti gli esempi ci
sono cinque punti e mezzo di accuratezza, da 90,2 a 95,8, e il risultato si
ripete con tutti e tre i semi. Lo studente con il maestro arriva a un punto dal
maestro stesso, pur avendo duecentoquarantanove volte meno parametri e
centoventi etichette invece di ottocentonovantotto.

La condizione intermedia è la più istruttiva, perché separa due effetti che di
solito si descrivono come uno solo. Quando il maestro commenta soltanto i
centoventi esempi di cui lo studente ha già l’etichetta, lo studente guadagna
2,4 punti. È il contributo dei dubbi: lo studente apprende che un certo sette
somiglia a un uno e non a un otto, e lo apprende da un maestro che ha visto
ottocentonovantotto etichette. Se poi il maestro commenta anche gli altri
settecentosettantotto esempi, che lo studente da solo non può usare perché non
ne ha l’etichetta, i punti guadagnati sono altri 3,2.

La spiegazione elegante, secondo cui il maestro dice dieci cose per ogni
esempio invece di una, è quindi vera, ma rende conto di meno della metà del
risultato.
Il resto ha una ragione più prosaica: [il maestro trasforma esempi di cui lo
studente non ha l’etichetta in esempi utilizzabili]{.pt-matita}.

Entrambi i guadagni, però, dipendono da quanto il maestro ne sa più dello
studente. Lo si vede cambiando maestro: prima un maestro addestrato sulle
stesse centoventi etichette dello studente, poi uno addestrato sulla sola prima
metà dei dati, e infine il maestro di prima con uno studente che ha tutte le
etichette.

```python
meta = len(X) // 2
casi = (("sulle sole 120 dello studente", addestra_maestro(Xpoche, ypoche),
         Xpoche, ypoche),
        (f"sui primi {meta} esempi", addestra_maestro(X[:meta], y[:meta]),
         Xpoche, ypoche),
        ("su tutti, studente con tutte", maestro, X, y))
print(f"{'maestro addestrato':<30}{'maestro':>10}{'senza':>10}"
      f"{'sui suoi':>10}{'su tutti':>10}")
for nome, m, Xp, yp in casi:
    medie = [sum(p) / len(p) for p in tre_condizioni(m, Xp, yp)]
    print(f"{nome:<30}{accuratezza(m):>9.1f}%"
          + "".join(f"{v:>9.1f}%" for v in medie))
```

```text
maestro addestrato               maestro     senza  sui suoi  su tutti
sulle sole 120 dello studente      91.0%     90.2%     90.0%     90.1%
sui primi 449 esempi               94.0%     90.2%     92.0%     93.5%
su tutti, studente con tutte       96.9%     95.7%     95.8%     95.8%
```

Un maestro che ha visto soltanto le centoventi etichette dello studente non
porta niente con i suoi commenti, né sugli esempi etichettati né sugli altri.
I dubbi di un maestro, quindi, valgono quanto ciò che il maestro sa in più
rispetto allo studente.

Quando il maestro non ha mai visto la seconda metà dei dati, i due guadagni
scendono da 2,4 e 3,2 punti a 1,8 e 1,5, e il secondo scende più del primo. La
ragione è che il maestro di prima aveva visto le etichette di quegli esempi, e
con i suoi commenti in parte le trasmetteva allo studente. Per questo la quota
che la scomposizione attribuisce ai dati non etichettati è un limite
superiore. La distillazione comprende entrambi gli effetti, e chi descrive
soltanto quello dei dubbi attribuisce a un meccanismo elegante un guadagno che
viene soprattutto da un meccanismo banale.

Il caso dello studente con tutte le etichette mostra infine che cosa
l’esperimento non dimostra, cioè che imitare sia meglio che imparare. Con tutte
le ottocentonovantotto etichette, infatti, lo studente arriva da solo al 95,7%,
e il maestro non aggiunge più niente.

Resta da esaminare il caso del maestro che sbaglia. Al maestro si danno
etichette sbagliate per tre esempi su dieci, sostituendo ciascuna con una cifra
estratta a caso fra le altre nove, e poi lo si fa commentare come prima.

```python
caso = torch.Generator().manual_seed(0)       # un sorteggio a parte
sbagliate = y.clone()
quali = torch.rand(len(y), generator=caso) < 0.3
spostamento = torch.randint(1, 10, (int(quali.sum()),), generator=caso)
sbagliate[quali] = (y[quali] + spostamento) % 10     # sempre una cifra diversa
confuso = addestra_maestro(X, sbagliate)
senza, sui_suoi, su_tutti = [sum(p) / len(p)
                             for p in tre_condizioni(confuso, Xpoche, ypoche)]
print(f"etichette sbagliate date al maestro: "
      f"{(sbagliate != y).float().mean() * 100:.1f}%")
print(f"maestro: {accuratezza(confuso):.1f}%")
print(f"studente senza maestro {senza:.1f}%, col maestro sui 120 "
      f"{sui_suoi:.1f}%, su tutti {su_tutti:.1f}%")
```

```text
etichette sbagliate date al maestro: 30.7%
maestro: 74.1%
studente senza maestro 90.2%, col maestro sui 120 63.0%, su tutti 81.2%
```

Lo studente scende al di sotto di quello senza maestro, e molto al di sotto
quando il maestro commenta soltanto i suoi centoventi esempi. Su quegli esempi,
infatti, le etichette giuste pesano tre parti su dieci e i commenti sbagliati
sette, e prevalgono i commenti. Un maestro sbagliato fa peggio di nessun
maestro, almeno con le proporzioni di questo codice; se al maestro si desse un
peso minore, le etichette conterebbero di più.

Un’ultima verifica riguarda la formula della perdita. Quando si alza la
temperatura il termine del maestro si indebolisce, e il codice lo compensa
moltiplicandolo per $T^2$, cioè per sedici. Chiamiamo spinta del maestro la
norma del gradiente di questo termine rispetto ai logit dello studente. Se la
spinta diminuisse come $1/T^2$, ogni raddoppio della temperatura la dividerebbe
per quattro, e l’esponente con cui diminuisce, calcolato fra una temperatura e
il suo doppio, varrebbe 2. Lo misuriamo sullo studente appena creato, prima di
qualunque addestramento.

```python
import math


def spinta(z_studente, T):
    """Quanto tira il termine morbido: la norma del suo gradiente rispetto ai
    logit dello studente, su tutti gli esempi."""
    z = z_studente.detach().clone().requires_grad_(True)
    with torch.no_grad():
        bersaglio = F.softmax(maestro(X) / T, dim=1)
    perdita = F.kl_div(F.log_softmax(z / T, dim=1), bersaglio, reduction="sum")
    perdita.backward()
    return z.grad.norm().item()


with torch.no_grad():
    z_nuovo = crea([64, 16, 10], seme=1)(X)
    print(f"scarto tipico dei logit del maestro: {maestro(X).std():.1f}")
for a, b in ((1, 2), (2, 4), (4, 8), (8, 16)):
    calo = spinta(z_nuovo, b) / spinta(z_nuovo, a)
    kappa = -math.log(calo) / math.log(b / a)
    print(f"esponente fra T={a} e T={b}: {kappa:.2f}")
rapporto = spinta(z_nuovo, 4) / spinta(z_nuovo, 1)
print(f"spinta a T=4 rispetto a T=1: {rapporto:.2f}")
print(f"la stessa, moltiplicata per 16: {16 * rapporto:.2f}")
```

```text
scarto tipico dei logit del maestro: 10.6
esponente fra T=1 e T=2: 1.01
esponente fra T=2 e T=4: 1.13
esponente fra T=4 e T=8: 1.59
esponente fra T=8 e T=16: 2.11
spinta a T=4 rispetto a T=1: 0.23
la stessa, moltiplicata per 16: 3.64
```

Fino a $T = 4$ la spinta diminuisce quasi come $1/T$, e non come $1/T^2$;
l’esponente arriva a 2 soltanto fra 8 e 16. Alla temperatura del codice,
quindi, il fattore sedici non riporta la spinta al valore di partenza, ma la
porta a 3,6 volte quel valore. Lo studente, perciò, dà al maestro un peso
maggiore delle sette parti su dieci che il codice gli assegna.

`````{tab} Elementare

```{admonition} Da ricordare
:class: important
- Un modello, invece di rispondere «7», risponde con dieci numeri, che dicono
  quanto crede in ciascuna delle dieci cifre. L’etichetta vera ne contiene uno;
  la risposta del maestro li contiene tutti e dieci.
- Un maestro ben addestrato è troppo sicuro di sé, e i numeri interessanti,
  quelli sulle altre cifre, sono così piccoli che si perdono nei decimali. Per
  questo si ammorbidiscono le sue risposte con la temperatura, come si
  schiariscono le ombre di una fotografia troppo contrastata: il soggetto resta
  il più chiaro di tutti, e intanto nel buio ricompare il dettaglio che c’era.
- Il guadagno ha due componenti. Uno studente minuscolo con centoventi
  etichette arriva al 90,2%; con i commenti del maestro sugli stessi centoventi
  esempi sale al 92,6% (+2,4: i dubbi di un maestro che ha visto più
  etichette); con i commenti anche sugli esempi di cui non ha l’etichetta
  arriva al 95,8% (+3,2 in più). La parte maggiore viene dalla possibilità di
  usare esempi senza etichetta, che però il maestro aveva visto etichettati.
- Il maestro trasmette ciò che sa in più rispetto allo studente: un maestro
  addestrato sulle stesse centoventi etichette dello studente non porta niente.
- Lo studente eredita anche gli errori del maestro e, se al maestro vanno sette
  parti su dieci, gli dà più retta che alle proprie etichette: un maestro
  addestrato con tre etichette su dieci sbagliate porta lo studente sotto lo
  studente senza maestro. Un maestro sbagliato fa peggio di nessun maestro.
```

`````

`````{tab} Superiore

```{admonition} Da ricordare
:class: important
- La temperatura nella softmax, $p_i(T) = e^{z_i/T} / \sum_j e^{z_j/T}$,
  appiattisce la distribuzione e rende numericamente significativi i rapporti
  fra le probabilità piccole. Le probabilità del maestro così ottenute sono i
  bersagli morbidi.
- La perdita è
  $(1-\alpha)\mathcal{L}_{\text{dura}} + \alpha T^2 \mathrm{KL}(p^t(T)\|p^s(T))$
  {cite}`hinton2015distilling`, con il termine duro calcolato a $T=1$ (e
  $T = 1$ anche in inferenza). Il fattore $T^2$ mantiene i due termini sulla
  stessa scala solo se la temperatura è alta rispetto ai logit; in questo
  limite, se i logit hanno anche media nulla, la distillazione si riduce alla
  regressione sui logit {cite}`ba2014deep`. A $T=4$, con lo studente appena
  creato, il fattore sovracompensa di 3,6 volte, e $\alpha$ riassorbe la
  differenza.
- L’ablazione a tre condizioni separa i due contributi: 90,2% senza maestro,
  92,6% con il maestro sui soli esempi etichettati, 95,8% con il maestro su
  tutti gli esempi (il maestro è al 96,9%, ed è addestrato su 898 etichette).
  Entrambi i contributi dipendono da quanto il maestro ne sa più dello
  studente: un maestro addestrato sulle sole 120 etichette dello studente non
  porta niente, uno addestrato sulla metà dei dati riduce i guadagni a 1,8 e
  1,5, e i guadagni spariscono quando lo studente ha tutte le etichette. Il 3,2
  attribuito ai dati non etichettati è un limite superiore, perché il maestro
  ne ha viste le etichette.
- Un maestro addestrato con il 30% di etichette sbagliate porta lo studente
  sotto lo studente senza maestro (81,2% contro 90,2%, e 63,0% se commenta
  soltanto gli esempi etichettati), perché con $\alpha = 0{,}7$ il termine
  morbido pesa più di quello duro.
- La distillazione è l’unica delle tre leve in cui l’architettura finale si
  sceglie, invece di ereditarla dal modello di partenza: la quantizzazione
  restituisce la rete che ha ricevuto, con i numeri rappresentati su meno bit,
  e la potatura restituisce la stessa rete con alcuni pesi azzerati, o con
  qualche riga in meno se la sparsità è strutturata.
```

`````

In sintesi, il maestro trasmette allo studente più di quanto dica l’etichetta,
ma soltanto ciò che sa in più rispetto allo studente, e il guadagno maggiore
viene dagli esempi che può commentare anche se non hanno un’etichetta. Con la
distillazione si conclude l’esame delle tre leve, e la
sezione {doc}`«Starci non è rispondere» <far-rispondere-in-fretta>` spiega
perché ridurre un modello non basti a farlo rispondere in fretta.
